"""MoNe equations 3-11 and appendix A.2 ported to Qwen3. See report 126 for choices."""

import torch
from jaxtyping import Bool, Float, Float32, Int
from torch import nn
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

# The initial weights broadcast across passages. After the first write each
# head has a separate pair of input projections and an output projection per passage.
FastWeights = tuple[
    Float[torch.Tensor, "*batch H d_m d_f"],
    Float[torch.Tensor, "*batch H d_m d_f"],
    Float[torch.Tensor, "*batch H d_f d_m"],
]
MemoryState = tuple[FastWeights, FastWeights | tuple[float, float, float]]


def adapter(inp, out, rank):
    a = nn.Linear(inp, rank, bias=False)
    b = nn.Linear(rank, out, bias=False)
    nn.init.zeros_(b.weight)
    return nn.Sequential(a, b)


def read(q: Float[torch.Tensor, "B H S d_m"], weights: FastWeights) -> Float[torch.Tensor, "B H S d_m"]:
    a: Float[torch.Tensor, "*batch H d_m d_f"]
    b: Float[torch.Tensor, "*batch H d_m d_f"]
    c: Float[torch.Tensor, "*batch H d_f d_m"]
    a, b, c = weights
    return (F.silu(q @ a) * (q @ b)) @ c


def step(
    weights: FastWeights,
    momentum: FastWeights | tuple[float, float, float],
    k: Float[torch.Tensor, "B H C d_m"],
    v: Float[torch.Tensor, "B H C d_m"],
    eta: Float[torch.Tensor, "B H C 1"],
    beta: Float[torch.Tensor, "B H 1 1"],
) -> MemoryState:
    # Row-vector storage. Negative gradient of -v^T M(k) averaged over the segment.
    a: Float[torch.Tensor, "*batch H d_m d_f"]
    b: Float[torch.Tensor, "*batch H d_m d_f"]
    c: Float[torch.Tensor, "*batch H d_f d_m"]
    a, b, c = weights
    u: Float[torch.Tensor, "B H C d_f"]
    w: Float[torch.Tensor, "B H C d_f"]
    u, w = k @ a, k @ b
    sig: Float[torch.Tensor, "B H C d_f"] = u.sigmoid()
    h: Float[torch.Tensor, "B H C d_f"] = u * sig
    y: Float[torch.Tensor, "B H C d_m"] = v * eta / k.size(-2)
    dh: Float[torch.Tensor, "B H C d_f"] = y @ c.transpose(-1, -2)
    kt: Float[torch.Tensor, "B H d_m C"] = k.transpose(-1, -2)
    updates: FastWeights = (
        kt @ (dh * w * sig * (1 + u * (1 - sig))),
        kt @ (dh * h),
        (h * w).transpose(-1, -2) @ y,
    )
    velocity: FastWeights = tuple(beta * prev + delta for prev, delta in zip(momentum, updates))
    return tuple(F.normalize(t + dv, dim=-2) for t, dv in zip(weights, velocity)), velocity


class Memory(nn.Module):
    def __init__(self, att, rank, heads):
        super().__init__()
        d = att.k_proj.out_features
        self.heads = heads
        self.head_dim = att.head_dim
        self.width = d // heads
        assert d % heads == 0 and d == att.v_proj.out_features == att.q_proj.in_features
        self.lora = nn.ModuleList(
            adapter(t.in_features, t.out_features, rank) for t in (att.q_proj, att.k_proj, att.v_proj)
        )
        self.initial: Float[torch.Tensor, "3 H d_m d_m"] = nn.Parameter(
            F.normalize(torch.randn(3, heads, self.width, self.width), dim=-2)
        )
        self.scale: Float[torch.Tensor, "2 D_model"] = nn.Parameter(torch.ones(2, d))
        self.bias: Float[torch.Tensor, "2 D_model"] = nn.Parameter(torch.zeros(2, d))
        self.lr = nn.Linear(d, heads)
        self.decay = nn.Linear(d, heads)
        self.gate = nn.Linear(d, heads)

    def address(self, z: Float[torch.Tensor, "B S D_model"], i) -> Float[torch.Tensor, "B H S d_m"]:
        return F.normalize(
            F.silu(z * self.scale[i] + self.bias[i])
            .view(*z.shape[:2], self.heads, self.width)
            .transpose(1, 2),
            dim=-1,
        )

    def write(
        self,
        x: Float[torch.Tensor, "B S D_model"],
        raw: list[Float[torch.Tensor, "B S D_proj"]],
        rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]],
        state: MemoryState,
        dim,
    ) -> MemoryState:
        w, mu = state
        n, t = x.shape[:2]
        k: Float[torch.Tensor, "B h_kv S d_head"] = (
            (raw[1] + self.lora[1](x)).view(n, t, -1, dim).transpose(1, 2)
        )
        _, k = apply_rotary_pos_emb(k, k, *rope)
        # Regroup h_kv attention heads into H memory heads [B, H, S, d_m].
        memory_k: Float[torch.Tensor, "B H S d_m"] = self.address(k.transpose(1, 2).flatten(2), 1)
        v: Float[torch.Tensor, "B H S d_m"] = (
            F.silu(raw[2] + self.lora[2](x)).view(n, t, self.heads, self.width).transpose(1, 2)
        )
        eta: Float[torch.Tensor, "B H S 1"] = F.softplus(self.lr(x)).transpose(1, 2).unsqueeze(-1)
        beta: Float[torch.Tensor, "B H 1 1"] = self.decay(x.mean(1)).sigmoid()[:, :, None, None]
        with torch.autocast(x.device.type, enabled=False):
            return step(w, mu, memory_k.float(), v.float(), eta.float(), beta.float())

    def retrieve(
        self, x: Float[torch.Tensor, "B S D_model"], raw: Float[torch.Tensor, "B S D_q"], w: FastWeights
    ) -> Float[torch.Tensor, "B S D_model"]:
        n, t = x.shape[:2]
        # GQA query groups share a key. Average within each group to recover KV width.
        q: Float[torch.Tensor, "B S h_kv group d_head"] = (raw + self.lora[0](x)).reshape(
            n, t, self.heads * self.width // self.head_dim, -1, self.head_dim
        )
        # Pool each query group before regrouping into [B, H, S, d_m].
        memory_q: Float[torch.Tensor, "B H S d_m"] = self.address(q.mean(3).flatten(2), 0)
        r: Float[torch.Tensor, "B H S d_m"] = read(memory_q, w)
        g: Float[torch.Tensor, "B S H 1"] = F.silu(self.gate(x)).unsqueeze(-1)
        return (F.rms_norm(r.float(), (self.width,), eps=1e-6).transpose(1, 2) * g).flatten(2)


def build(model, seed, rank=128, heads=4):
    model.requires_grad_(False).eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        mem = nn.ModuleList(Memory(layer.self_attn, rank, heads) for layer in model.model.layers)
    return mem.to(next(model.parameters()).device)


def forward_segment(
    model, mem, ids: Int[torch.Tensor, "B S"], states: list[MemoryState], writing
) -> list[MemoryState] | Float32[torch.Tensor, "B vocab_size"]:
    n, t = ids.shape
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    pos: Int[torch.Tensor, "S"] = torch.arange(t, device=x.device)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(x, pos[None])
    )
    mask: Bool[torch.Tensor, "S 2*S"] = (pos[:, None] >= pos[None, :]).repeat(1, 2)
    new: list[MemoryState] = []
    for i, (layer, m) in enumerate(zip(model.model.layers, mem, strict=True)):
        att = layer.self_attn
        dim = att.head_dim
        u: Float[torch.Tensor, "B S D_model"] = layer.input_layernorm(x)
        raw: list[Float[torch.Tensor, "B S D_proj"]] = [
            proj(u) for proj in (att.q_proj, att.k_proj, att.v_proj)
        ]
        q: Float[torch.Tensor, "B S h_q d_head"]
        k: Float[torch.Tensor, "B S h_kv d_head"]
        v: Float[torch.Tensor, "B S h_kv d_head"]
        q, k, v = [z.view(n, t, -1, dim) for z in raw]
        # RoPE takes [B, h_q or h_kv, S, d_head].
        q_heads: Float[torch.Tensor, "B h_q S d_head"]
        k_heads: Float[torch.Tensor, "B h_kv S d_head"]
        q_heads, k_heads = apply_rotary_pos_emb(
            att.q_norm(q).transpose(1, 2), att.k_norm(k).transpose(1, 2), *rope
        )
        if writing:
            new.append(m.write(u, raw, rope, states[i], dim))
        h: Float[torch.Tensor, "B S D_model"] = m.retrieve(u, raw[0], states[i][0])
        mk: Float[torch.Tensor, "B h_kv S d_head"] = att.k_norm(att.k_proj(h).view(n, t, -1, dim)).transpose(
            1, 2
        )
        _, mk = apply_rotary_pos_emb(mk, mk, *rope)
        mv: Float[torch.Tensor, "B h_kv S d_head"] = att.v_proj(h).view(n, t, -1, dim).transpose(1, 2)
        copies = q_heads.size(1) // k_heads.size(1)
        key: Float[torch.Tensor, "B h_q 2*S d_head"] = torch.cat((k_heads, mk), 2).repeat_interleave(
            copies, 1
        )
        value: Float[torch.Tensor, "B h_q 2*S d_head"] = torch.cat(
            (v.transpose(1, 2), mv), 2
        ).repeat_interleave(copies, 1)
        y: Float[torch.Tensor, "B h_q S d_head"] = F.scaled_dot_product_attention(
            q_heads, key, value, attn_mask=mask, scale=att.scaling
        )
        x = x + att.o_proj(y.transpose(1, 2).flatten(2))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    if writing:
        return new
    return model.lm_head(model.model.norm(x[:, -1])).float()


def encode(model, mem, context: Int[torch.Tensor, "B T"], size=512) -> list[MemoryState]:
    states: list[MemoryState] = [(m.initial.unbind(), (0.0, 0.0, 0.0)) for m in mem]
    for ids in context.split(size, 1):
        states = forward_segment(model, mem, ids, states, True)
    return states


def answer(
    model, mem, query: Int[torch.Tensor, "B S"], states: list[MemoryState]
) -> Float32[torch.Tensor, "B vocab_size"]:
    return forward_segment(model, mem, query, states, False)
