"""Inference-only, one cache per equal-length batch for shared memory A and J."""

from dataclasses import fields, is_dataclass
from typing import TypedDict
import torch
from jaxtyping import Bool, Float, Float32, Int
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from architectures.taal.qwen.head_memory import gradients
from architectures.taal.gated_delta import GatedDeltaAdapter, GatedDeltaState


class LayerCache(TypedDict, total=False):
    # Two fast weights followed by their momentum buffers.
    weights: tuple[Float[torch.Tensor, "B 1 d_head d_head"], ...]
    partial: tuple[
        Float[torch.Tensor, "B P h_kv d_head"],
        Float[torch.Tensor, "B P h_kv d_head"],
        Float[torch.Tensor, "B P 3"],
    ]
    kv: tuple[Float[torch.Tensor, "B h_kv S_retained d_head"], ...]
    delta: GatedDeltaState


def stream_memory(
    m,
    u: Float[torch.Tensor, "B S D_model"],
    q: Float[torch.Tensor, "B S h_q d_head"],
    k: Float[torch.Tensor, "B S h_kv d_head"],
    v: Float[torch.Tensor, "B S h_kv d_head"],
    buf: LayerCache,
    offset=0,
) -> Float[torch.Tensor, "B S h_q d_head"]:
    assert m.arm == "shared" and not len(m.delta)
    n, t, h, d = k.shape
    q, k = [F.rms_norm(z, (d,), eps=1e-6) for z in (q, k)]
    ctrl: Float[torch.Tensor, "B S 3"] = m.controls(u).sigmoid()
    if "weights" in buf:
        a: Float[torch.Tensor, "B 1 d_head d_head"]
        b: Float[torch.Tensor, "B 1 d_head d_head"]
        ma: Float[torch.Tensor, "B 1 d_head d_head"]
        mb: Float[torch.Tensor, "B 1 d_head d_head"]
        a, b, ma, mb = buf["weights"]
        # Prepend P pending positions to the S incoming keys, values and controls.
        k, v, ctrl = [torch.cat((old, z), 1) for old, z in zip(buf["partial"], (k, v, ctrl))]
    else:
        a, b = [z.unsqueeze(0).expand(n, -1, -1, -1).clone() for z in (m.a, m.b)]
        ma, mb = torch.zeros_like(a), torch.zeros_like(b)

    def read(z: Float[torch.Tensor, "B C h_q d_head"]) -> Float[torch.Tensor, "B C h_q d_head"]:
        return (F.silu(z.reshape(n, 1, -1, d) @ a) @ b).reshape_as(z)

    prior = k.shape[1] - t
    first = 0
    out: list[Float[torch.Tensor, "B C h_q d_head"]] = []
    for end in range(8, k.shape[1] + 1, 8):
        idx = end - prior - 1
        if idx > first:
            out.append(read(q[:, first:idx]))
        block = slice(end - 8, end)
        theta: Float[torch.Tensor, "B 1 8*h_kv 1"] = (
            ctrl[:, block, 0][:, :, None].expand(n, 8, h).reshape(n, 1, -1, 1) / h
        )
        da: Float[torch.Tensor, "B 1 d_head d_head"]
        db: Float[torch.Tensor, "B 1 d_head d_head"]
        da, db = gradients(
            a, b, k[:, block].reshape(n, 1, -1, d), v[:, block].reshape(n, 1, -1, d), theta, m.dot
        )
        scale: Float[torch.Tensor, "B 1 1 1"] = (
            (da.square() + db.square()).sum((-1, -2), keepdim=True).clamp_min(1).sqrt()
        )
        keep: Float[torch.Tensor, "B 1 1 1"] = ctrl[:, end - 1, 1, None, None, None]
        decay: Float[torch.Tensor, "B 1 1 1"] = 1 - ctrl[:, end - 1, 2, None, None, None]
        intervention = getattr(m, "write_interventions", {}).get(offset + idx - 7)
        if intervention not in (None, "hold"):
            raise ValueError("Unsupported cached write intervention")
        if intervention != "hold":
            ma, mb = keep * ma - da / scale, keep * mb - db / scale
            a, b = decay * a + ma, decay * b + mb
        out.append(read(q[:, idx : idx + 1]))
        first = idx + 1
    if first < t:
        out.append(read(q[:, first:]))
    buf["weights"] = a, b, ma, mb
    start = k.shape[1] // 8 * 8
    buf["partial"] = tuple(z[:, start:].clone() for z in (k, v, ctrl))
    return torch.cat(out, 1)


def storage_bytes(cache):
    seen = set()

    def size(v):
        if isinstance(v, torch.Tensor):
            s = v.untyped_storage()
            if s.data_ptr() in seen:
                return 0
            seen.add(s.data_ptr())
            return s.nbytes()
        if isinstance(v, dict):
            return sum(map(size, v.values()))
        if isinstance(v, (list, tuple)):
            return sum(map(size, v))
        if is_dataclass(v):
            return sum(size(getattr(v, f.name)) for f in fields(v))
        return 0

    return size(cache)


@torch.inference_mode()
def cached(
    model, mem, ids: Int[torch.Tensor, "B S"], cache, window=128
) -> Float32[torch.Tensor, "B vocab_size"]:
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    n, t = ids.shape
    offset = cache.get("pos", 0)
    pos: Int[torch.Tensor, "S"] = torch.arange(offset, offset + t, device=ids.device)
    past = min(offset, window)
    dist: Int[torch.Tensor, "S S_kv"] = (
        pos[:, None] - torch.arange(offset - past, offset + t, device=ids.device)[None]
    )
    mask: Bool[torch.Tensor, "S S_kv"] = (dist >= 0) & (dist < window)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(x, pos[None])
    )
    for i, layer in enumerate(model.model.layers):
        buf = cache.setdefault(i, {})
        m = mem[str(i)] if str(i) in mem else None
        if isinstance(m, GatedDeltaAdapter):
            x, state = m(x, buf.get("delta"))
            for field in fields(state):
                z = getattr(state, field.name)
                if z is not None:
                    setattr(state, field.name, z.clone())
            buf["delta"] = state
            m = None
        u: Float[torch.Tensor, "B S D_model"] = layer.input_layernorm(x)
        att = layer.self_attn
        shape = (n, t, -1, att.head_dim)
        q: Float[torch.Tensor, "B S h_q d_head"] = att.q_norm(att.q_proj(u).view(shape))
        k: Float[torch.Tensor, "B S h_kv d_head"] = att.k_norm(att.k_proj(u).view(shape))
        v: Float[torch.Tensor, "B S h_kv d_head"] = att.v_proj(u).view(shape)
        qr: Float[torch.Tensor, "B h_q S d_head"]
        kr: Float[torch.Tensor, "B h_kv S d_head"]
        qr, kr = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), *rope)
        new: list[Float[torch.Tensor, "B h_kv S_kv d_head"]] = [kr, v.transpose(1, 2)]
        if m is not None:
            r: Float[torch.Tensor, "B S h_q d_head"] = stream_memory(m, u, q, k, v, buf, offset)
            if m.kv:
                h: Float[torch.Tensor, "B S D_model"] = att.o_proj(
                    (F.rms_norm(r, (att.head_dim,)) * m.gate.tanh()).flatten(2)
                )
                km: Float[torch.Tensor, "B S h_kv d_head"] = att.k_norm(att.k_proj(h).view(shape))
                _, km = apply_rotary_pos_emb(q.transpose(1, 2), km.transpose(1, 2), *rope)
                new.extend([km, att.v_proj(h).view(shape).transpose(1, 2)])
        if offset:
            new = [torch.cat((a, b), 2) for a, b in zip(buf["kv"], new, strict=True)]
        buf["kv"] = tuple(z[:, :, -window:].clone() for z in new)
        keys: Float[torch.Tensor, "B h_kv S_attn d_head"]
        values: Float[torch.Tensor, "B h_kv S_attn d_head"]
        keys, values = new[:2]
        active: Bool[torch.Tensor, "S S_attn"] = mask
        if len(new) == 4:
            keys, values = torch.cat(new[::2], 2), torch.cat(new[1::2], 2)
            active = mask.repeat(1, 2)
        copies = q.size(2) // k.size(2)
        y: Float[torch.Tensor, "B S h_q d_head"] = F.scaled_dot_product_attention(
            qr,
            keys.repeat_interleave(copies, 1),
            values.repeat_interleave(copies, 1),
            attn_mask=active,
            scale=att.scaling,
        ).transpose(1, 2)
        if m is not None and m.additive:
            read: Float[torch.Tensor, "B S h_q d_head"] = (
                F.rms_norm(r, (att.head_dim,)) if getattr(m, "direct_rms", False) else r
            )
            direct: Float[torch.Tensor, "B S h_q d_head"] = read * m.gate.tanh()
            if hasattr(m, "direct_until"):
                direct = direct * (pos < m.direct_until)[None, :, None, None]
            y = y + direct
        x = x + att.o_proj(y.flatten(2))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    cache["pos"] = offset + t
    return model.lm_head(model.model.norm(x[:, -1])).float()
