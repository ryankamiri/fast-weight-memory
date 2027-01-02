"""CoNAM on a Qwen3 backbone. Only the fast weights persist between writing and reading."""

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from architectures.conam import shapes as ms
from architectures.conam.memory import (
    LOCAL_WEIGHT,
    WINDOW,
    Address,
    HeadMemory,
    adapter,
    read,
    widen,
)

STOP_POSITIONS = 9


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
    """One bank of memory heads per layer. Supply a fresh, frozen Qwen3 backbone."""

    vocab: Float[torch.Tensor, "vocab_size D_model"]

    def __init__(self, model, config):
        super().__init__()
        self.block = config["block"]
        self.eos = config["eos"]
        if self.block <= 0:
            raise ValueError("The block size must be positive")
        if not 0 <= self.eos < model.config.vocab_size:
            raise ValueError("EOS must be a valid token ID")
        if any(
            getattr(layer.self_attn, "_conam_attached", False)
            for layer in model.model.layers
        ):
            raise ValueError("Construct CoNAM with a fresh backbone")
        self.model = model.eval().requires_grad_(False)
        self.register_buffer(
            "vocab",
            F.normalize(model.model.embed_tokens.weight.detach(), dim=-1),
            persistent=False,
        )
        self.mem = nn.ModuleList(
            HeadMemory(layer.self_attn, config["memory_rank"], config["heads"])
            for layer in model.model.layers
        ).to(model.device)
        self.backbone_lora = nn.ModuleList()
        self._init_readout(config)

    def _init_readout(self, config):
        """Build the complete reader. The trainer introduces its components in stages."""
        d = self.model.config.hidden_size
        device = self.model.device
        self.output = adapter(d, d, 8).to(device)
        for layer in self.mem:
            layer.widen_initial()
        self.direct = nn.Linear(d, d, bias=False, device=device)
        self.address = Address(self.vocab, self.mem[0].width)
        self.halt = nn.Parameter(self.vocab.new_zeros(d + STOP_POSITIONS))
        self.attach(config["backbone_rank"])

    def attach(self, rank):
        if self.backbone_lora:
            raise ValueError("Backbone adapters already attached")
        for block in self.model.model.layers:
            block.self_attn._conam_attached = True
            for proj in (block.self_attn.q_proj, block.self_attn.v_proj):
                branch = adapter(proj.in_features, proj.out_features, rank).to(
                    self.model.device
                )
                self.backbone_lora.append(branch)

                def add(module, inputs, out, adapter=branch):
                    return out + adapter(inputs[0].float()).to(out.dtype)

                proj.register_forward_hook(add)

    def local(
        self, ids: Int[torch.Tensor, "B T"]
    ) -> Float[torch.Tensor, "B 1 T d_m"] | None:
        return self.address(ids, self.vocab) if self.address is not None else None

    def write(
        self,
        ids: Int[torch.Tensor, "B T"],
        positions: Int[torch.Tensor, "B N"] | None = None,
    ) -> tuple[list[ms.Weights], list[Float[torch.Tensor, "B H N d_m"]]]:
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("Expected nonempty passages with shape [B, T]")
        backbone = self.model.model
        states: list[ms.WriteState] = []
        targets: list[Float[torch.Tensor, "B H N d_m"]] = []
        for layer in self.mem:
            weights: ms.Weights = tuple(layer.initial)
            states.append(
                (widen(weights) if self.halt is not None else weights, (0.0, 0.0))
            )
        # Training retains the original batched projection and gradient order.
        # During inference only the preceding window crosses a block boundary.
        local = self.local(ids) if torch.is_grad_enabled() else None
        for start in range(0, ids.size(1), self.block):
            x: Float[torch.Tensor, "B C D_model"] = backbone.embed_tokens(
                ids[:, start : start + self.block]
            )
            rope = backbone.rotary_emb(
                x, torch.arange(x.size(1), device=ids.device)[None]
            )
            loc = None
            if local is not None:
                loc = local[:, :, start : start + self.block]
            elif self.address is not None:
                left = max(0, start - WINDOW)
                loc = self.local(ids[:, left : start + self.block])[
                    :, :, start - left :
                ]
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
    ) -> tuple[ms.LayerRead, ms.Logits, Float[torch.Tensor, ""] | None]:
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
                q = F.normalize(q + LOCAL_WEIGHT * local, dim=-1)
            initial = tuple(F.normalize(w, dim=-2) for w in layer.initial)
            if self.halt is not None:
                initial = widen(initial)
                weights = banks[i]
                if repeats != 1:
                    weights = tuple(w.repeat_interleave(repeats, 0) for w in weights)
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

    def decode(
        self,
        x: ms.LayerRead,
        base: ms.Logits,
        head: Float[torch.Tensor, "D_model H*d_m"],
        start: int = 0,
    ) -> tuple[ms.Logits, ms.Logits, Float[torch.Tensor, "R S"]]:
        """Score answer positions starting at start. Stopping is a separate decision."""
        direct: ms.Logits = 32 * (F.normalize(F.linear(x, head), dim=-1) @ self.vocab.T)
        scores = base + direct
        if start == 0:
            scores[:, 0] = direct[:, 0]
        scores[:, :, self.eos] = -1e5
        if self.eos == 151645:
            scores[:, :, 151643] = -1e5
        positions = torch.arange(start, start + x.size(1), device=x.device)
        bias = self.halt[-STOP_POSITIONS:][positions.clamp_max(STOP_POSITIONS - 1)]
        stop = 16 * (F.normalize(x, dim=-1) @ self.halt[:-STOP_POSITIONS] + bias)
        return scores, direct, stop
