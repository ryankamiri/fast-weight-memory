"""Matched Qwen memory pilots. The local path never uses the low-rank weights."""

import torch
from jaxtyping import Bool, Float, Float32, Int
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from architectures.taal.qwen.head_memory import HeadMemory

ARMS = dict(
    A="shared",
    B="all-depth",
    C="late",
    D="virtual-kv",
    E="memory-lora",
    F="dot",
    G="virtual-lora",
    H="deep-virtual-lora-dot",
    I="virtual-lora-dot",
)


def recipe(arm):
    return dict(
        arm=arm,
        name=ARMS[arm],
        layers=list(range(28)) if arm in "BH" else [25, 26, 27] if arm == "C" else [12, 18, 24],
        kv=arm in "DGHI",
        rank=8 if arm in "EGHI" else 0,
        dot=arm in "FHI",
        seed=42,
    )


def build(model, cfg):
    model.requires_grad_(False).eval()
    modules = nn.ModuleDict()
    c = model.config
    with torch.random.fork_rng(devices=[]):
        for i in cfg["layers"]:
            torch.manual_seed(cfg["seed"] + i)
            m = HeadMemory(c, "shared")
            m.dot = cfg["dot"]
            m.kv = cfg["kv"]
            m.direct_rms = cfg.get("direct_rms", False)
            m.additive = not m.kv or cfg.get("dual", False)
            m.delta = nn.ModuleList()
            rank = cfg["rank"]
            if rank:
                torch.manual_seed(10000 + cfg["seed"] + i)
                for h in [c.num_attention_heads, c.num_key_value_heads, c.num_key_value_heads]:
                    down = nn.Linear(c.hidden_size, rank, bias=False)
                    up = nn.Linear(rank, h * c.head_dim, bias=False)
                    nn.init.zeros_(up.weight)
                    m.delta.append(nn.Sequential(down, up))
            modules[str(i)] = m
    return modules.to(next(model.parameters()).device)


def logits(
    model,
    mem,
    ids: Int[torch.Tensor, "B S"],
    freeze_at=None,
    window=128,
    trace: dict[int, Float[torch.Tensor, "B h_q d_head"]] | None = None,
    swap_cache=False,
    exchange_at=None,
    last_indices: Int[torch.Tensor, "*positions #B"] | None = None,
) -> Float32[torch.Tensor, "*positions B vocab_size"]:
    boundary = freeze_at if exchange_at is None else exchange_at
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    n, t = ids.shape
    pos: Int[torch.Tensor, "S"] = torch.arange(t, device=ids.device)
    dist: Int[torch.Tensor, "S S"] = pos[:, None] - pos[None, :]
    mask: Bool[torch.Tensor, "S S"] = (dist >= 0) & (dist < window)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(x, pos[None])
    )
    for i, layer in enumerate(model.model.layers):
        u: Float[torch.Tensor, "B S D_model"] = layer.input_layernorm(x)
        att = layer.self_attn
        shape = (n, t, -1, att.head_dim)
        raw: list[Float[torch.Tensor, "B S D_proj"]] = [p(u) for p in (att.q_proj, att.k_proj, att.v_proj)]
        q: Float[torch.Tensor, "B S h_q d_head"]
        k: Float[torch.Tensor, "B S h_kv d_head"]
        v: Float[torch.Tensor, "B S h_kv d_head"]
        q, k, v = [a.view(shape) for a in raw]
        q, k = att.q_norm(q), att.k_norm(k)
        qr: Float[torch.Tensor, "B h_q S d_head"]
        kr: Float[torch.Tensor, "B h_kv S_kv d_head"]
        qr, kr = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), *rope)
        vr: Float[torch.Tensor, "B h_kv S_kv d_head"] = v.transpose(1, 2)
        copies = q.size(2) // k.size(2)
        m = mem[str(i)] if str(i) in mem else None
        active_mask: Bool[torch.Tensor, "S S_kv"] = mask
        if m is not None:
            mq: Float[torch.Tensor, "B S h_q d_head"]
            mk: Float[torch.Tensor, "B S h_kv d_head"]
            mv: Float[torch.Tensor, "B S h_kv d_head"]
            mq, mk, mv = q, k, v
            if len(m.delta):
                mq, mk, mv = [(a + 2 * p(u)).view(shape) for a, p in zip(raw, m.delta, strict=True)]
                mq, mk = att.q_norm(mq), att.k_norm(mk)
            r: Float[torch.Tensor, "B S h_q d_head"] = m(u, mq, mk, mv, freeze_at)
            if trace is not None:
                trace[i] = r[:, -1].detach().cpu()
            if m.kv:
                # Project h_q concatenated reads back to D_model.
                h: Float[torch.Tensor, "B S D_model"] = att.o_proj(
                    (F.rms_norm(r, (att.head_dim,)) * m.gate.tanh()).flatten(2)
                )
                km: Float[torch.Tensor, "B S h_kv d_head"] = att.k_norm(att.k_proj(h).view(shape))
                _, km = apply_rotary_pos_emb(q.transpose(1, 2), km.transpose(1, 2), *rope)
                vm: Float[torch.Tensor, "B h_kv S_kv d_head"] = att.v_proj(h).view(shape).transpose(1, 2)
                kr, vr = torch.cat([kr, km], 2), torch.cat([vr, vm], 2)
                active_mask = mask.repeat(1, 2)
        if swap_cache:
            assert boundary and n == 2
            prefix: Float[torch.Tensor, "B S_prefix h_q d_head"] = F.scaled_dot_product_attention(
                qr[:, :, :boundary],
                kr.repeat_interleave(copies, 1),
                vr.repeat_interleave(copies, 1),
                attn_mask=active_mask[:boundary],
                scale=att.scaling,
            ).transpose(1, 2)

            def exchange(z: Float[torch.Tensor, "2 h_kv S d_head"]) -> Float[torch.Tensor, "2 h_kv S d_head"]:
                return torch.cat([z[:, :, :boundary].flip(0), z[:, :, boundary:]], 2)

            kr, vr = (torch.cat([exchange(piece) for piece in z.split(t, 2)], 2) for z in (kr, vr))
        y: Float[torch.Tensor, "B S h_q d_head"] = F.scaled_dot_product_attention(
            qr,
            kr.repeat_interleave(copies, 1),
            vr.repeat_interleave(copies, 1),
            attn_mask=active_mask,
            scale=att.scaling,
        ).transpose(1, 2)
        if swap_cache:
            y = torch.cat([prefix, y[:, boundary:]], 1)
        if m is not None and m.additive:
            read: Float[torch.Tensor, "B S h_q d_head"] = (
                F.rms_norm(r, (att.head_dim,)) if getattr(m, "direct_rms", False) else r
            )
            direct: Float[torch.Tensor, "B S h_q d_head"] = read * m.gate.tanh()
            if hasattr(m, "direct_cap"):
                size: Float[torch.Tensor, "B S"] = att.o_proj(direct.flatten(2)).norm(dim=-1)
                scale: Float[torch.Tensor, "B S"] = (
                    m.direct_cap * x.norm(dim=-1) / size.clamp_min(1e-12)
                ).clamp_max(1.0)
                direct = direct * scale[..., None, None]
            if hasattr(m, "direct_until"):
                direct = direct * (pos < m.direct_until)[None, :, None, None]
            y = y + direct
        x = x + att.o_proj(y.flatten(2))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    last: Float[torch.Tensor, "*positions B D_model"] = (
        x[:, -1] if last_indices is None else x[torch.arange(n, device=x.device), last_indices]
    )
    return model.lm_head(model.model.norm(last)).float()
