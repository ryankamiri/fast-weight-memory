"""Teacher-forced questions and the early curriculum's question-conditioned stop head."""

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Int
from torch import nn

from architectures.conam import shapes as ms
from architectures.conam.memory import adapter
from architectures.conam.model import CoNAM


class CurriculumModel(CoNAM):
    def __init__(self, host, config):
        torch.manual_seed(config["seed"])
        super().__init__(host, config)

    def _init_readout(self, config):
        # Preserve the RNG draws of the original disabled router and copy scorer.
        d = self.model.config.hidden_size
        device = self.model.device
        torch.manual_seed(config["seed"] + 700)
        router = nn.Linear(d, 2, bias=False, device=device)
        nn.init.normal_(router.weight, std=0.02)
        nn.Linear(d, 2, bias=False, device=device)
        self.output = adapter(d, d, 8).to(device)
        self.controller = nn.Sequential(
            nn.Linear(46, 32), nn.SiLU(), nn.Linear(32, 1)
        ).to(device)
        nn.init.zeros_(self.controller[-1].weight)
        nn.init.zeros_(self.controller[-1].bias)
        for layer in self.mem:
            layer.widen_initial()
        self.direct = nn.Linear(d, d, bias=False, device=device)
        self.address = None
        self.halt = None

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
