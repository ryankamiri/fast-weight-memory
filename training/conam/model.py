"""The one-bank CoNAM forward pass, including the smaller pretraining network."""

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from architectures.taal.qwen import memory_shapes as ms
from architectures.taal.qwen import mone


def widen(weights: ms.Weights) -> ms.Weights:
    """Study 206 doubled the hidden width again, sharing the learned parameters."""
    a, b = weights
    return torch.cat((a, a.roll(1, -2)), -1), F.normalize(
        torch.cat((b, b.roll(1, -1)), -2), dim=-2
    )


def update(
    state: ms.WriteState,
    key: ms.WriteVectors,
    value: ms.WriteVectors,
    strength: ms.WriteStrength,
    beta: ms.MomentumCoefficient,
) -> ms.WriteState:
    (a, b), momentum = state
    u: Float[torch.Tensor, "B H C d_f"] = key @ a
    sig: Float[torch.Tensor, "B H C d_f"] = u.sigmoid()
    hidden: Float[torch.Tensor, "B H C d_f"] = u * sig
    target: ms.WriteVectors = value * strength / key.size(-2)
    back: Float[torch.Tensor, "B H C d_f"] = target @ b.transpose(-1, -2)
    grad: ms.Weights = (
        key.transpose(-1, -2) @ (back * sig * (1 + u * (1 - sig))),
        hidden.transpose(-1, -2) @ target,
    )
    velocity: ms.Weights = tuple(
        beta * prev + delta for prev, delta in zip(momentum, grad, strict=True)
    )
    return (
        F.normalize(a + velocity[0], dim=-2),
        F.normalize(b + velocity[1], dim=-2),
    ), velocity


class Address(nn.Module):
    code: Float[torch.Tensor, "vocab_size d_m"]

    def __init__(self, vocab: Float[torch.Tensor, "vocab_size D_model"], width: int):
        super().__init__()
        self.value: Float[torch.Tensor, "d_m d_m"] = nn.Parameter(
            torch.eye(width, device=vocab.device)
        )
        codes = torch.randn(
            len(vocab), width, generator=torch.Generator().manual_seed(196)
        )
        self.register_buffer(
            "code", F.normalize(codes, dim=-1).to(vocab.device), persistent=False
        )
        self.where = nn.Linear(vocab.size(1), 1, bias=False, device=vocab.device)
        nn.init.zeros_(self.where.weight)
        self.proj: Float[torch.Tensor, "d_m d_m"] = nn.Parameter(
            torch.eye(width, device=vocab.device)
        )

    def forward(
        self,
        tokens: Int[torch.Tensor, "B S"],
        vocab: Float[torch.Tensor, "vocab_size D_model"],
    ) -> Float[torch.Tensor, "B 1 S d_m"]:
        raw: Float[torch.Tensor, "B S d_m"] = self.code[tokens]
        scores: Float[torch.Tensor, "B S"] = self.where(vocab[tokens]).squeeze(-1) * 10
        weights: Float[torch.Tensor, "B S w"] = (
            F.pad(scores, (12, 0), value=-100.0).unfold(1, 12, 1)[:, :-1].softmax(-1)
        )
        pool: Float[torch.Tensor, "B S d_m"] = (
            F.pad(raw, (0, 0, 12, 0)).unfold(1, 12, 1)[:, :-1] * weights.unsqueeze(2)
        ).sum(-1)
        return F.normalize(pool @ self.proj, dim=-1)[:, None]


class HeadMemory(mone.Memory):
    def widen_initial(self):
        a, b = self.initial.detach()[[0, 2]].unbind()
        x = torch.cat((a, F.normalize(torch.randn_like(a), dim=-2)), dim=-1)
        y = torch.cat((b, F.normalize(torch.randn_like(b), dim=-2)), dim=-2)
        del self.initial
        self.initial = nn.ParameterList([x, F.normalize(y, dim=-2)])

    def query(
        self, raw: Float[torch.Tensor, "R S D_q"], u: Float[torch.Tensor, "R S D_model"]
    ) -> ms.HeadRead:
        z: Float[torch.Tensor, "R S D_q"] = raw + self.lora[0](u)
        grouped: Float[torch.Tensor, "R S H_kv groups d_head"] = z.reshape(
            *z.shape[:2], self.heads * self.width // self.head_dim, -1, self.head_dim
        )
        return self.address(grouped.mean(3).flatten(2), 0)

    def write_block(
        self,
        attention,
        u: Float[torch.Tensor, "B C D_model"],
        rope,
        state: ms.WriteState,
        local: Float[torch.Tensor, "B 1 C d_m"] | None,
        adapter: Address | None,
    ):
        batch, size, _ = u.shape
        raw_key: Float[torch.Tensor, "B C D_kv"] = attention.k_proj(u)
        raw_value: Float[torch.Tensor, "B C D_kv"] = attention.v_proj(u)
        key: Float[torch.Tensor, "B H_kv C d_head"] = (
            (raw_key + self.lora[1](u))
            .view(batch, size, -1, self.head_dim)
            .transpose(1, 2)
        )
        _, key = apply_rotary_pos_emb(key, key, *rope)
        k: ms.WriteVectors = self.address(key.transpose(1, 2).flatten(2), 1)
        v: ms.WriteVectors = (
            F.silu(raw_value + self.lora[2](u))
            .view(batch, size, self.heads, self.width)
            .transpose(1, 2)
        )
        eta: ms.WriteStrength = F.softplus(self.lr(u)).transpose(1, 2).unsqueeze(-1)
        beta: ms.MomentumCoefficient = self.decay(u.mean(1)).sigmoid()[:, :, None, None]
        if adapter is not None:
            k = F.normalize(k + 0.15 * local, dim=-1)
            v = v @ adapter.value
        return update(state, k, v, eta, beta), v


def read(q: ms.HeadRead, weights: ms.Weights) -> ms.HeadRead:
    return F.silu(q @ weights[0]) @ weights[1]


def inject(
    block,
    residual: Float[torch.Tensor, "R S D_model"],
    raw: list[Float[torch.Tensor, "R S D_proj"]],
    memory: ms.LayerRead,
    rope,
    mask: Bool[torch.Tensor, "S 2*S"],
) -> Float[torch.Tensor, "R S D_model"]:
    att = block.self_attn

    def heads(
        z: Float[torch.Tensor, "R S D_proj"],
    ) -> Float[torch.Tensor, "R h S d_head"]:
        return z.view(*z.shape[:2], -1, att.head_dim).transpose(1, 2)

    q, k = apply_rotary_pos_emb(
        att.q_norm(heads(raw[0])), att.k_norm(heads(raw[1])), *rope
    )
    mk = att.k_norm(heads(att.k_proj(memory)))
    _, mk = apply_rotary_pos_emb(mk, mk, *rope)
    copies = q.size(1) // k.size(1)
    keys: Float[torch.Tensor, "R H_q 2*S d_head"] = torch.cat(
        [k, mk], 2
    ).repeat_interleave(copies, 1)
    values: Float[torch.Tensor, "R H_q 2*S d_head"] = torch.cat(
        [heads(raw[2]), heads(att.v_proj(memory))], 2
    ).repeat_interleave(copies, 1)
    attended: Float[torch.Tensor, "R H_q S d_head"] = F.scaled_dot_product_attention(
        q, keys, values, attn_mask=mask, scale=att.scaling
    )
    x: Float[torch.Tensor, "R S D_model"] = residual + att.o_proj(
        attended.transpose(1, 2).flatten(2)
    )
    return x + block.mlp(block.post_attention_layernorm(x))


class CoNAM(nn.Module):
    """Keep the host frozen. Adapters are attached only when their training starts."""

    vocab: Float[torch.Tensor, "vocab_size D_model"]

    def __init__(self, model, config):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.block = config["block"]
        self.eos = config["eos"]
        d = model.config.hidden_size
        self.register_buffer(
            "vocab",
            F.normalize(model.model.embed_tokens.weight.detach(), dim=-1),
            persistent=False,
        )
        torch.manual_seed(config["seed"])
        self.mem = nn.ModuleList(
            HeadMemory(layer.self_attn, config["memory_rank"], config["heads"])
            for layer in model.model.layers
        ).to(model.device)
        # Match the RNG draws of the disabled router and copy scorer in the
        # original initialization. Neither participates in CoNAM's forward pass.
        torch.manual_seed(config["seed"] + 700)
        router = nn.Linear(d, 2, bias=False, device=model.device)
        nn.init.normal_(router.weight, std=0.02)
        nn.Linear(d, 2, bias=False, device=model.device)
        self.output = mone.adapter(d, d, 8).to(model.device)
        self.controller = nn.Sequential(
            nn.Linear(46, 32), nn.SiLU(), nn.Linear(32, 1)
        ).to(model.device)
        nn.init.zeros_(self.controller[-1].weight)
        nn.init.zeros_(self.controller[-1].bias)
        for layer in self.mem:
            layer.widen_initial()
        self.direct = nn.Linear(d, d, bias=False, device=model.device)
        self.address = None
        self.halt = None
        self.backbone_lora = nn.ModuleList()

    def attach(self, rank):
        torch.manual_seed(209)
        for block in self.model.model.layers:
            for proj in (block.self_attn.q_proj, block.self_attn.v_proj):
                adapter = mone.adapter(proj.in_features, proj.out_features, rank).to(
                    self.model.device
                )
                self.backbone_lora.append(adapter)

                def add(module, inputs, out, adapter=adapter):
                    return out + adapter(inputs[0].float()).to(out.dtype)

                proj.register_forward_hook(add)

    def local(
        self, ids: Int[torch.Tensor, "B T"]
    ) -> Float[torch.Tensor, "B 1 T d_m"] | None:
        return self.address(ids, self.vocab) if self.address is not None else None

    def write(
        self, ids: Int[torch.Tensor, "B T"], positions: Int[torch.Tensor, "B N"] | None
    ):
        backbone = self.model.model
        states: list[ms.WriteState] = []
        targets: list[Float[torch.Tensor, "B H N d_m"]] = []
        for layer in self.mem:
            weights: ms.Weights = tuple(layer.initial)
            states.append(
                (widen(weights) if self.halt is not None else weights, (0.0, 0.0))
            )
        local = self.local(ids)
        for start in range(0, ids.size(1), self.block):
            x: Float[torch.Tensor, "B C D_model"] = backbone.embed_tokens(
                ids[:, start : start + self.block]
            )
            rope = backbone.rotary_emb(
                x, torch.arange(x.size(1), device=ids.device)[None]
            )
            loc = None if local is None else local[:, :, start : start + self.block]
            for i, block in enumerate(backbone.layers):
                layer = self.mem[i]
                states[i], v = layer.write_block(
                    block.self_attn,
                    block.input_layernorm(x),
                    rope,
                    states[i],
                    loc,
                    self.address,
                )
                if positions is not None:
                    index: Int[torch.Tensor, "B H N d_m"] = positions[
                        :, None, :, None
                    ].expand(-1, layer.heads, -1, layer.width)
                    targets.append(v.gather(2, index).detach())
                if i + 1 < len(self.mem):
                    x = block(x, position_embeddings=rope, use_cache=False)
                    if isinstance(x, tuple):
                        x = x[0]
        return [state[0] for state in states], targets

    def retrieve(
        self,
        ids: Int[torch.Tensor, "R S"],
        size: int,
        banks: list[ms.Weights],
        targets: list[Float[torch.Tensor, "B H N d_m"]],
        repeats: int,
    ):
        backbone = self.model.model
        x: Float[torch.Tensor, "R S D_model"] = backbone.embed_tokens(ids)
        pos = torch.arange(ids.size(1), device=ids.device)
        rope = backbone.rotary_emb(x, pos[None])
        mask: Bool[torch.Tensor, "S 2*S"] = (pos[:, None] >= pos[None, :]).repeat(1, 2)
        if self.halt is None:
            banks = [
                tuple(w.repeat_interleave(repeats, 0) for w in weights)
                for weights in banks
            ]
        local = self.local(ids)
        parts: list[ms.LayerRead] = []
        matches: list[Float[torch.Tensor, "R H"]] = []
        for i, block in enumerate(backbone.layers):
            layer = self.mem[i]
            u = block.input_layernorm(x)
            attention = block.self_attn
            raw = [p(u) for p in (attention.q_proj, attention.k_proj, attention.v_proj)]
            q: ms.HeadRead = layer.query(raw[0], u)
            if local is not None:
                q = F.normalize(q + 0.15 * local, dim=-1)
            initial = tuple(F.normalize(w, dim=-2) for w in layer.initial)
            if self.halt is not None:
                initial = widen(initial)
                weights = tuple(w.repeat_interleave(repeats, 0) for w in banks[i])
                delta = read(q, weights) - read(q, initial)
            else:
                reference = read(q, initial)
                delta = read(q, banks[i]) - reference
            norm: ms.HeadRead = F.rms_norm(delta, (layer.width,), eps=1e-12)
            if targets:
                target = (
                    targets[i]
                    .transpose(1, 2)
                    .reshape(len(ids), layer.heads, layer.width)
                )
                matches.append(
                    (
                        F.normalize(delta[:, :, -size], dim=-1)
                        * F.normalize(target, dim=-1)
                    ).sum(-1)
                )
            out: ms.LayerRead = (
                norm.transpose(1, 2) * F.silu(layer.gate(u)).unsqueeze(-1)
            ).flatten(2)
            parts.append(out[:, -size:])
            x = inject(block, x, raw, out, rope, mask)
        final = backbone.norm(x[:, -size:])
        logits: ms.Logits = self.model.lm_head(final + self.output(final)).float()
        return (
            torch.stack(parts).mean(0),
            logits,
            torch.stack(matches).mean() if matches else None,
        )

    def question_stop(
        self, z: ms.Logits, q: Int[torch.Tensor, "R S_query"]
    ) -> ms.Logits:
        size = z.size(1)
        feat = (
            F.one_hot(torch.arange(size, device=q.device), 10)
            .float()[None]
            .expand(len(q), -1, -1)
        )
        vals, idx = z.detach().topk(2, -1)
        scores = torch.cat(
            [
                vals / 20,
                (vals[:, :, :1] - vals[:, :, 1:]) / 10,
                ((idx[:, :, :1] >= 15) & (idx[:, :, :1] <= 24)).float(),
            ],
            -1,
        )
        emb = self.model.model.embed_tokens(q)
        summary = F.rms_norm(emb, (emb.size(-1),)).mean(1)[:, :32]
        features = torch.cat([feat, scores, summary[:, None].expand(-1, size, -1)], -1)
        z = z.clone()
        z[:, :, self.eos] += 64 * self.controller(features).squeeze(-1)
        return z

    def features(self, batch, value_target=False):
        rows = [row for b in batch for row in b["rows"]]

        def ids(items):
            return torch.tensor(items, device=self.model.device, dtype=torch.long)

        q: Int[torch.Tensor, "R S_query"] = ids([r["q"] for r in rows])
        size = max(len(r["y"]) for r in rows)
        y: Int[torch.Tensor, "R S_target"] = ids(
            [r["y"] + [self.eos] * (size - len(r["y"])) for r in rows]
        )
        mask: Bool[torch.Tensor, "R S_target"] = (
            torch.arange(size, device=q.device)[None, :]
            < ids([len(r["y"]) for r in rows])[:, None]
        )
        positions: Int[torch.Tensor, "B N"] | None = (
            ids([[r["pos"] for r in b["rows"]] for b in batch])
            if value_target
            else None
        )
        banks, targets = self.write(ids([b["ctx"] for b in batch]), positions)
        rep, logits, match = self.retrieve(
            torch.cat([q, y[:, :-1]], 1), size, banks, targets, len(batch[0]["rows"])
        )
        if self.halt is None:
            logits = self.question_stop(logits, q)
        return rep, logits, y, mask, match
