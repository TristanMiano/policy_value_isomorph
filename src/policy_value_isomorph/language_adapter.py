"""Optional local next-token policy. Model weights and the Transformers dependency stay external."""

from __future__ import annotations

from functools import lru_cache
from random import Random
from typing import Sequence

import numpy as np

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


class LanguageWeights:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, local_path: str | None = None) -> "LanguageWeights":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        location = local_path or MODEL_ID
        options = dict(local_files_only=bool(local_path), trust_remote_code=False)
        if local_path is None:
            options["revision"] = REVISION
        tokenizer = AutoTokenizer.from_pretrained(location, **options)
        model = AutoModelForCausalLM.from_pretrained(
            location, use_safetensors=True, torch_dtype=torch.float32, **options
        )
        return cls(model, tokenizer)

    def prefix(self, text: str) -> tuple[int, ...]:
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    @lru_cache(maxsize=4)
    def row(self, history: tuple[int, ...]) -> np.ndarray:
        import torch

        if not history or len(history) > self.model.config.max_position_embeddings:
            raise ValueError("expected a nonempty prefix inside the context window")
        with torch.inference_mode():
            logits = self.model(
                input_ids=torch.tensor([history], dtype=torch.long), use_cache=False
            ).logits
        row = logits[0, -1].cpu().numpy().astype(np.float64)
        row.setflags(write=False)
        return row


class LanguageAdapter:
    def __init__(self, weights: LanguageWeights, access: str):
        if access not in {"choices", "samples", "scores"}:
            raise ValueError("unknown observation channel")
        self._weights = weights
        self.access = access

    @property
    def capabilities(self):
        base = {"action", "constrained", "sample"}
        return frozenset(base | ({"logits", "probabilities"} if self.access == "scores" else set()))

    def encode(self, history: tuple[int, ...]) -> tuple[int, ...]:
        return history

    def action(self, history: tuple[int, ...]) -> int:
        return int(self._weights.row(history).argmax())

    def constrained(
        self, history: tuple[int, ...], menu: Sequence[int], rng: Random | None = None
    ) -> int:
        row = self._weights.row(history)
        offered = sorted(menu)
        if (
            not offered
            or len(set(offered)) != len(offered)
            or offered[0] < 0
            or offered[-1] >= len(row)
        ):
            raise ValueError("expected distinct vocabulary IDs")
        return int(offered[np.argmax(row[offered])])

    def logits(self, history):
        if self.access != "scores":
            raise NotImplementedError("source exposes no numerical scores in this mode")
        return self._weights.row(history).copy()

    def probabilities(self, history):
        logits = self.logits(history)
        w = np.exp(logits - logits.max())
        return w / w.sum()

    def sample(self, history, rng: Random):
        if self.access == "choices":
            return self.action(history)
        row = self._weights.row(history)
        return rng.choices(range(len(row)), weights=np.exp(row - row.max()))[0]
