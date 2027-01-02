"""Full-prompt two-fact pilots. Frozen Qwen, no original adapters or cached decoding."""

from typing import TypedDict

import torch
from jaxtyping import Bool, Float, Int
from torch import nn
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class HeadTrace(TypedDict):
    query: Float[torch.Tensor, "B h_q d_head"]
    keys: Float[torch.Tensor, "B S h_kv d_head"]
    read: Float[torch.Tensor, "B h_q d_head"]
    gate: Float[torch.Tensor, "h_q 1"]


def gradients(
    a: Float[torch.Tensor, "B H d_m d_f"],
    b: Float[torch.Tensor, "B H d_f d_m"],
    k: Float[torch.Tensor, "B H C d_m"],
    v: Float[torch.Tensor, "B H C d_m"],
    strength: Float[torch.Tensor, "B #H C 1"],
    dot=False,
) -> tuple[Float[torch.Tensor, "B H d_m d_f"], Float[torch.Tensor, "B H d_f d_m"]]:
    """Weighted sum over positions of per-coordinate MSE, averaged over heads in bank."""
    z: Float[torch.Tensor, "B H C d_f"] = k @ a
    s: Float[torch.Tensor, "B H C d_f"] = z.sigmoid()
    h: Float[torch.Tensor, "B H C d_f"] = z * s
    dy: Float[torch.Tensor, "B H C d_m"] = -v * strength if dot else (h @ b - v) * strength * (2 / v.size(-1))
    dz: Float[torch.Tensor, "B H C d_f"] = (dy @ b.mT) * (s + z * s * (1 - s))
    return k.mT @ dz, h.mT @ dy


class HeadMemory(nn.Module):
    # Each bank groups h_kv / H key heads and h_q / H query heads.
    a: Float[torch.Tensor, "H d_head d_head"]
    b: Float[torch.Tensor, "H d_head d_head"]

    def __init__(self, config, arm):
        super().__init__()
        self.arm = arm
        self.dot = False
        d = config.head_dim
        self.banks = config.num_key_value_heads if arm == "per-head" else 1
        # Identical initial function across banks and arms. No aliasing after initialization.
        for name in ("a", "b"):
            w: Float[torch.Tensor, "1 d_head d_head"] = torch.empty(1, d, d).uniform_(-(d**-0.5), d**-0.5)
            setattr(self, name, nn.Parameter(w.repeat(self.banks, 1, 1)))
        self.gate: Float[torch.Tensor, "h_q 1"] = nn.Parameter(
            torch.full((config.num_attention_heads, 1), 0.05)
        )
        self.controls = nn.Linear(config.hidden_size, 3)
        nn.init.zeros_(self.controls.weight)
        with torch.no_grad():
            self.controls.bias.copy_(torch.tensor([0.1, 0.9, 0.01]).logit())

    def forward(
        self,
        x: Float[torch.Tensor, "B S D_model"],
        q: Float[torch.Tensor, "B S h_q d_head"],
        k: Float[torch.Tensor, "B S h_kv d_head"],
        v: Float[torch.Tensor, "B S h_kv d_head"],
        freeze_at=None,
    ) -> Float[torch.Tensor, "B S h_q d_head"]:
        # [batch,time,heads,width]. Equalize scale without rotating pretrained directions.
        n, t, h, d = k.shape
        g = self.banks
        q, k = (F.rms_norm(u, (d,), eps=1e-6) for u in (q, k))
        if self.arm == "shifted":
            # At time t use K[t-1] and V[t]. A zero key has exactly zero gradient.
            k = torch.cat((torch.zeros_like(k[:, :1]), k[:, :-1]), 1)

        def group(z: Float[torch.Tensor, "B S h d_head"]) -> Float[torch.Tensor, "B H S h_group d_head"]:
            return z.reshape(n, t, g, -1, d).transpose(1, 2)

        q_grouped: Float[torch.Tensor, "B H S h_q_group d_head"]
        k_grouped: Float[torch.Tensor, "B H S h_kv_group d_head"]
        v_grouped: Float[torch.Tensor, "B H S h_kv_group d_head"]
        q_grouped, k_grouped, v_grouped = map(group, (q, k, v))
        theta: Float[torch.Tensor, "B S"]
        eta: Float[torch.Tensor, "B S"]
        alpha: Float[torch.Tensor, "B S"]
        theta, eta, alpha = self.controls(x).sigmoid().unbind(-1)
        a: Float[torch.Tensor, "B H d_head d_head"]
        b: Float[torch.Tensor, "B H d_head d_head"]
        a, b = (p.unsqueeze(0).expand(n, -1, -1, -1) for p in (self.a, self.b))
        ma: Float[torch.Tensor, "B H d_head d_head"]
        mb: Float[torch.Tensor, "B H d_head d_head"]
        ma, mb = torch.zeros_like(a), torch.zeros_like(b)
        reads: list[Float[torch.Tensor, "B H C h_q_group d_head"]] = []

        def read(
            u: Float[torch.Tensor, "B H C h_q_group d_head"],
        ) -> Float[torch.Tensor, "B H C h_q_group d_head"]:
            return (F.silu(u.flatten(2, 3) @ a) @ b).reshape_as(u)

        for i in range(0, t, 8):
            j = i + 8
            if j > t or (freeze_at is not None and j > freeze_at):
                reads.append(read(q_grouped[:, :, i:]))
                break
            reads.append(read(q_grouped[:, :, i : j - 1]))
            keys: Float[torch.Tensor, "B H N_write d_head"] = k_grouped[:, :, i:j].flatten(2, 3)
            values: Float[torch.Tensor, "B H N_write d_head"] = v_grouped[:, :, i:j].flatten(2, 3)
            weight: Float[torch.Tensor, "B 1 N_write 1"] = theta[:, None, i:j, None].expand(
                n, 1, 8, h // g
            ).reshape(n, 1, -1, 1) / (h // g)
            da: Float[torch.Tensor, "B H d_head d_head"]
            db: Float[torch.Tensor, "B H d_head d_head"]
            da, db = gradients(a, b, keys, values, weight, self.dot)
            norm: Float[torch.Tensor, "B H 1 1"] = (
                (da.square() + db.square()).sum((-1, -2), keepdim=True).clamp_min(1).sqrt()
            )
            keep: Float[torch.Tensor, "B 1 1 1"] = eta[:, j - 1, None, None, None]
            decay: Float[torch.Tensor, "B 1 1 1"] = 1 - alpha[:, j - 1, None, None, None]
            intervention = getattr(self, "write_interventions", {}).get(i)
            if intervention == "zero":
                da, db = torch.zeros_like(da), torch.zeros_like(db)
            if intervention != "hold":
                ma, mb = keep * ma - da / norm, keep * mb - db / norm
                a, b = decay * a + ma, decay * b + mb
            if hasattr(self, "state_observer"):
                self.state_observer(j, a, b, ma, mb)
            reads.append(read(q_grouped[:, :, j - 1 : j]))
            if j == getattr(self, "exchange_at", freeze_at) and getattr(self, "swap_state", False):
                a, b, ma, mb = (u.flip(0) for u in (a, b, ma, mb))
        return torch.cat(reads, 2).transpose(1, 2).reshape(n, t, -1, d)


def make_memories(model, cfg):
    model.requires_grad_(False).eval()
    return nn.ModuleDict({str(i): HeadMemory(model.config, cfg["arm"]) for i in cfg["layers_zero_based"]})


def hidden(
    model, memories, ids: Int[torch.Tensor, "B S"], window=128, trace: dict[int, HeadTrace] | None = None
) -> Float[torch.Tensor, "B S D_model"]:
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    n, t = ids.shape
    pos: Int[torch.Tensor, "S"] = torch.arange(t, device=ids.device)
    distance: Int[torch.Tensor, "S S"] = pos[:, None] - pos[None, :]
    mask: Bool[torch.Tensor, "S S"] = (distance >= 0) & (distance < window)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(x, pos[None])
    )
    for i, layer in enumerate(model.model.layers):
        u: Float[torch.Tensor, "B S D_model"] = layer.input_layernorm(x)
        att = layer.self_attn
        shape = (n, t, -1, att.head_dim)
        q: Float[torch.Tensor, "B S h_q d_head"] = att.q_norm(att.q_proj(u).view(shape))
        k: Float[torch.Tensor, "B S h_kv d_head"] = att.k_norm(att.k_proj(u).view(shape))
        v: Float[torch.Tensor, "B S h_kv d_head"] = att.v_proj(u).view(shape)
        qr: Float[torch.Tensor, "B h_q S d_head"]
        kr: Float[torch.Tensor, "B h_kv S d_head"]
        qr, kr = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), *rope)
        copies = q.size(2) // k.size(2)
        local: Float[torch.Tensor, "B S h_q d_head"] = F.scaled_dot_product_attention(
            qr,
            kr.repeat_interleave(copies, 1),
            v.transpose(1, 2).repeat_interleave(copies, 1),
            attn_mask=mask,
            scale=att.scaling,
        ).transpose(1, 2)
        if str(i) in memories:
            mem = memories[str(i)]
            r: Float[torch.Tensor, "B S h_q d_head"] = mem(u, q, k, v)
            if trace is not None:
                trace[i] = dict(
                    query=q[:, -1].detach().cpu().clone(),
                    keys=k.detach().to(device="cpu", dtype=torch.float16),
                    read=r[:, -1].detach().cpu().clone(),
                    gate=mem.gate.detach().cpu().clone(),
                )
            local = local + r * mem.gate.tanh()
        x = x + att.o_proj(local.flatten(2))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.model.norm(x)
