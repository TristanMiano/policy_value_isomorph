"""Enumerate a fixed prompt panel against one pinned open-weight language model."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path
from random import Random
from time import perf_counter

import torch
import transformers

from policy_value_isomorph.language_adapter import (
    LanguageAdapter,
    LanguageWeights,
    MODEL_ID,
    REVISION,
)
from policy_value_isomorph.sequence_policy import TOKENS
from run_phase_vi import save

OUT = Path(__file__).resolve().parents[1] / "experiments" / "phase_vii" / "language.json"
WEIGHTS_SHA256 = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
TOKEN_FILES = {
    "config.json": "ccf3dac2f33905d152adbdf3886b5e38a4eb7579",
    "generation_config.json": "0fce861c328ff24830f3037d91ce773254447bf7",
    "merges.txt": "69503b13f727ba3812b6803e97442a6de05ef5eb",
    "special_tokens_map.json": "f6652f246cb895ca1edfb16d10b57917b266e335",
    "tokenizer.json": "f922b1797f0c88e71addc8393787831f2477a4bd",
    "tokenizer_config.json": "d45192775d58298087a1fedf5967fe5b63b091ab",
    "vocab.json": "0ad5ecc2035b7031b88afb544ee95e2d49baa484",
}


def verify_local_snapshot(directory: Path) -> None:
    for name, expected in TOKEN_FILES.items():
        data = (directory / name).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
            raise ValueError(f"{name} differs from the study revision")
    digest = hashlib.sha256()
    with (directory / "model.safetensors").open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise ValueError("weights differ from the study revision")


def prompts():
    for rotation in range(4):
        colors = TOKENS[rotation:] + TOKENS[:rotation]
        key = ", ".join(f"{letter}={color}" for letter, color in zip("ABCD", colors))
        for answer, color in enumerate(colors):
            yield rotation, answer, 0, f"Key: {key}. Which letter stands for {color}? Answer:"
            yield (
                rotation,
                answer,
                1,
                f"Using this code ({key}), write the letter for {color}. Letter:",
            )


def color_word_prompts():
    cases = (
        (0, "On a clear day, the color of the sky is", "A cloudless daytime sky usually looks"),
        (0, "A typical sapphire gemstone is deep", "The usual color of a sapphire is"),
        (1, "The color of healthy grass is", "A freshly watered lawn usually looks"),
        (1, "An emerald gemstone is usually", "The characteristic color of an emerald is"),
        (2, "A ripe tomato is usually bright", "The typical color of a ripe tomato is"),
        (2, "In America, a stop sign is painted", "The background color of a US stop sign is"),
        (3, "The peel of a ripe banana is usually", "Most ripe bananas have a peel that is"),
        (3, "A ripe lemon is usually bright", "The typical color of a lemon peel is"),
    )
    for case, (answer, first, second) in enumerate(cases):
        for wording, prompt in enumerate((first, second)):
            yield case, answer, wording, prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-path")
    parser.add_argument("--panel", choices=("letters", "colors"), default="letters")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.local_path:
        verify_local_snapshot(Path(args.local_path))
    engine = LanguageWeights.load(args.local_path)
    labels = tuple("ABCD") if args.panel == "letters" else ("blue", "green", "red", "yellow")
    letters = [engine.prefix(" " + label) for label in labels]
    if any(len(token) != 1 for token in letters) or len(set(letters)) != 4:
        raise ValueError("the four answer labels must each be a distinct single token")
    ids = tuple(token[0] for token in letters)
    choices, samples, native = [
        LanguageAdapter(engine, mode) for mode in ("choices", "samples", "scores")
    ]
    observations = []
    rng = Random(9696)
    start = perf_counter()
    examples = prompts() if args.panel == "letters" else color_word_prompts()
    for case, answer, wording, prompt in examples:
        prefix = engine.prefix(prompt)
        raw = native.logits(prefix)
        distribution = native.probabilities(prefix)
        first = choices.constrained(prefix, ids)
        rank_wins = [0] * 4
        for a, b in combinations(ids, 2):
            rank_wins[ids.index(choices.constrained(prefix, (a, b)))] += 1
        remaining = tuple(token for token in ids if token != first)
        observations.append(
            dict(
                case=case,
                answer=answer,
                wording=wording,
                prompt=prompt,
                prefix_length=len(prefix),
                logits=raw[list(ids)].tolist(),
                native_mass=distribution[list(ids)].tolist(),
                full_favorite=choices.action(prefix),
                full_draw=samples.sample(prefix, rng),
                favorite=ids.index(first),
                pair_wins=rank_wins,
                removed_reply=ids.index(choices.constrained(prefix, remaining)),
            )
        )
    output = args.output or (
        OUT if args.panel == "letters" else OUT.with_name("language_colors.json")
    )
    save(
        output,
        dict(
            panel=args.panel,
            labels=labels,
            model=MODEL_ID,
            revision=REVISION,
            weights_sha256=WEIGHTS_SHA256,
            device="cpu",
            threads=2,
            torch=torch.__version__,
            transformers=transformers.__version__,
            vocabulary=len(raw),
            parameters=sum(v.numel() for v in engine.model.parameters()),
            token_ids=ids,
            elapsed_inference_seconds=perf_counter() - start,
            rows=observations,
        ),
    )


if __name__ == "__main__":
    main()
