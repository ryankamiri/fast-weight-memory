"""Stage transitions, AdamW state and the training step shared by both curricula."""

from pathlib import Path

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import nn

from architectures.conam.checkpoint import recipe_fingerprint, run_id
from architectures.conam.memory import Address
from architectures.conam.model import STOP_POSITIONS
from training.conam.curriculum import batches
from training.conam.features import CurriculumModel
from training.conam.objectives import Scalar, early_loss, fact_loss, word_loss

# Original optimizer order, including the three groups added in study 209.
GROUPS = ("decoder", "address", "halt", "memory_lora", "memory_core", "backbone_lora")


class Fit:
    def __init__(self, host, config):
        self.config = config
        self.net = CurriculumModel(host, config)
        self.opt = None
        self.head = None
        self.stage_index = -1

    def _micro(self):
        net = self.net
        memory = list(net.mem.named_parameters())

        def group(parameters, peak):
            return {"params": list(parameters), "peak": peak}

        groups = [
            group([p for k, p in memory if (".lora." in k) == lora], lr)
            for lora, lr in [(False, 0.001), (True, 0.00005)]
        ]
        groups.extend(
            [
                group(net.output.parameters(), 0.001),
                dict(group(net.controller.parameters(), 0.02), weight_decay=0.0),
                group(net.direct.parameters(), 0.001),
            ]
        )
        self.opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.1)
        self.head = net.direct.weight

    def _decoder(self, fresh=False):
        self.net.requires_grad_(False)
        self.head = nn.Parameter(self.net.direct.weight.detach().clone())
        lr = (
            self.config["rates"]["decoder"]
            if fresh
            else self.config["decoder_start_lr"]
        )
        self.opt = torch.optim.AdamW([self.head], lr=lr, weight_decay=0.01)

    def _address(self):
        net = self.net
        net.address = Address(net.vocab, net.mem[0].width)
        self.opt.param_groups[0]["lr"] = self.config["rates"]["decoder"]
        self.opt.add_param_group(
            {
                "params": list(net.address.parameters()),
                "lr": self.config["rates"]["address"],
            }
        )

    def _binary_stop(self):
        self.net.halt = nn.Parameter(
            self.head.new_zeros(self.head.size(1) + STOP_POSITIONS)
        )
        self.opt.add_param_group(
            {"params": [self.net.halt], "lr": self.config["rates"]["halt"]}
        )

    def _unfreeze(self):
        net = self.net
        torch.manual_seed(209)
        net.attach(self.config["backbone_rank"])
        for lora, name in [(True, "memory_lora"), (False, "memory_core")]:
            params = [
                t.requires_grad_(True)
                for k, t in net.mem.named_parameters()
                if (".lora." in k) == lora
            ]
            self.opt.add_param_group(
                {"params": params, "lr": self.config["rates"][name]}
            )
        self.opt.add_param_group(
            {
                "params": list(net.backbone_lora.parameters()),
                "lr": self.config["rates"]["backbone_lora"],
            }
        )

    def _transition(self, stage):
        reset = stage.get("reset")
        if reset == "micro":
            self._micro()
        elif reset == "decoder":
            self._decoder()
        elif reset == "fresh":
            # Study 227 loaded F's optimizer groups, cleared all moments, skipped
            # the parameter copies and reinitialized the head and stop vector.
            self._decoder(fresh=True)
            self._address()
            self._binary_stop()
            self._unfreeze()
            nn.init.xavier_uniform_(self.head)
        elif stage["mode"] == "address":
            self._address()
        elif stage["mode"] == "joint":
            self._binary_stop()
        elif stage["mode"] == "numeric":
            self._unfreeze()
        if "scale" in stage:
            for group, name in zip(self.opt.param_groups, GROUPS, strict=True):
                group["lr"] = self.config["rates"][name] * stage["scale"]

    def offset(self):
        return int(self.opt.state.get(self.head, {}).get("step", 0))

    def begin(self, stage):
        index = self.stage_index + 1
        if index >= len(self.config["stages"]) or stage != self.config["stages"][index]:
            raise ValueError("Stages must be trained in curriculum order")
        if index:
            previous = self.config["stages"][index - 1]
            if self.offset() != previous["offset"] + previous["steps"]:
                raise ValueError("Complete the previous stage before advancing")
        self._transition(stage)
        if self.offset() != stage["offset"]:
            raise ValueError(f"AdamW offset mismatch at {stage['name']}")
        self.stage_index = index

    def save(self, path: Path):
        # Avoid serializing the frozen Qwen weights or the deterministic codebook.
        stage = self.config["stages"][self.stage_index]
        if self.offset() != stage["offset"] + stage["steps"]:
            raise ValueError("Refusing to save an incomplete stage")
        state = {
            k: t for k, t in self.net.state_dict().items() if not k.startswith("model.")
        }
        tmp = path.with_suffix(".partial")
        torch.save(
            {
                "recipe": recipe_fingerprint(self.config),
                "index": self.stage_index,
                "stage": run_id(stage),
                "net": state,
                "head": self.head.detach(),
                "opt": self.opt.state_dict(),
            },
            tmp,
        )
        tmp.replace(path)

    def restore(self, path: Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe_fingerprint(self.config) or self.stage_index != -1:
            raise ValueError("Resume requires the same recipe and a new trainer")
        index = state["index"]
        if not 0 <= index < len(self.config["stages"]):
            raise ValueError("Invalid stage index")
        if any(k.startswith("model.") for k in state["net"]):
            raise ValueError("Resume cannot replace the frozen backbone")
        stage = self.config["stages"][index]
        if run_id(stage) != state["stage"]:
            raise ValueError("Inconsistent stage name")
        for item in self.config["stages"][: index + 1]:
            self._transition(item)
        missing, extra = self.net.load_state_dict(state["net"], strict=False)
        if extra or any(not k.startswith("model.") for k in missing):
            raise ValueError("Incomplete CoNAM parameter state")
        with torch.no_grad():
            self.head.copy_(state["head"])
        self.opt.load_state_dict(state["opt"])
        if self.offset() != stage["offset"] + stage["steps"]:
            raise ValueError("Invalid saved AdamW step")
        self.stage_index = index

    def loss(self, stage, batch, rooms=None, features=None) -> Scalar:
        net = self.net
        mode = stage["mode"]
        if features is None:
            features = net.features(batch, mode == "micro")
        x, base, y, mask, match = features
        if net.halt is None:
            rep: Float[torch.Tensor, "R S_target D_model"] = F.normalize(
                F.linear(x, self.head), dim=-1
            )
            direct: Float[torch.Tensor, "R S_target vocab_size"] = 32 * (
                rep @ net.vocab.T
            )
            if mode != "micro":
                # Preserve the original frozen feature extraction's fp32 rounding.
                old = 32 * (F.normalize(net.direct(x), dim=-1) @ net.vocab.T)
                base = (base + old) - old
            return early_loss(
                mode, base + direct, direct, y, match, rep[:, 0] - net.vocab[y[:, 0]]
            )
        scores, direct, halt = net.decode(x, base, self.head)
        if stage["objective"] == "fact":
            return fact_loss(
                scores,
                direct,
                halt,
                y,
                rooms,
                len(batch[0]["rows"]),
                stage.get("phase"),
                net.eos,
            )
        return word_loss(
            scores, halt, y, mask, net.eos, stage["objective"] == "endpoint"
        )

    def step(self, stage, batch, rooms=None, features=None):
        self.opt.zero_grad(set_to_none=True)
        if stage["mode"] == "micro":
            warmup = min((self.offset() + 1) / self.config["warmup"], 1.0)
            for group in self.opt.param_groups:
                group["lr"] = group["peak"] * 0.5 * warmup
        loss = self.loss(stage, batch, rooms, features)
        loss.backward()
        params = [p for group in self.opt.param_groups for p in group["params"]]
        if stage["mode"] == "micro":
            # The three auxiliary heads were registered on layer zero.
            ordered = [
                self.net.mem[0],
                self.net.output,
                self.net.controller,
                self.net.direct,
                *list(self.net.mem)[1:],
            ]
            params = [p for module in ordered for p in module.parameters()]
        norm = nn.utils.clip_grad_norm_(
            params, self.config["clip"], error_if_nonfinite=True
        )
        self.opt.step()
        return loss.item(), norm.item()


def run_stage(fit: Fit, stage, data):
    fit.begin(stage)
    for i, batch in enumerate(batches(fit.config, stage, data), 1):
        features = None
        if stage["mode"] in ("decoder", "partners"):
            # The decoder studies extracted features four passages at a time.
            # Stream them to keep memory independent of the corpus size.
            with torch.no_grad():
                blocks = [
                    fit.net.features(batch[j : j + 4]) for j in range(0, len(batch), 4)
                ]
                features = tuple(
                    torch.cat([block[k] for block in blocks]) for k in range(4)
                ) + (None,)
        loss, norm = fit.step(stage, batch, data.get("rooms"), features)
        if i == 1 or i % 100 == 0 or i == stage["steps"]:
            print(
                f"{stage['name']} {i}/{stage['steps']} loss={loss:.6f} grad_norm={norm:.6f}",
                flush=True,
            )
    if fit.offset() != stage["offset"] + stage["steps"]:
        raise ValueError(f"Incomplete stage {stage['name']}")
