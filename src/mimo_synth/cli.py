"""mimo-synth CLI: generate, verify, publish."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress

from mimo_synth.client import MiMoClient
from mimo_synth.exporter import publish, to_arrow, write_jsonl
from mimo_synth.generator import Generator
from mimo_synth.recipes import get_recipe
from mimo_synth.verifier import Verifier


def cmd_generate(args: argparse.Namespace) -> int:
    load_dotenv()
    console = Console()
    recipe = get_recipe(args.recipe)
    client = MiMoClient()
    gen = Generator(recipe, client=client)
    ver = Verifier(recipe, client=client) if not args.no_verify else None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "raw.jsonl"
    kept_path = out_dir / "kept.jsonl"
    stats_path = out_dir / "stats.json"

    thresh = int(args.threshold)
    kept = 0
    total_tokens = 0
    t0 = time.perf_counter()
    with raw_path.open("w", encoding="utf-8") as raw_f, kept_path.open("w", encoding="utf-8") as kept_f, Progress(console=console) as pbar:
        task = pbar.add_task(f"generating {recipe.name}", total=args.n)
        for sample in gen.stream(args.n, workers=args.workers):
            rec = {
                "payload": sample.payload,
                "model": sample.model,
                "seed": sample.seed,
                "tokens_gen": sample.tokens,
            }
            total_tokens += sample.tokens
            if ver is not None:
                v = ver.score(sample)
                rec["score"] = v.score
                rec["score_reason"] = v.reason
                rec["tokens_verify"] = v.tokens
                total_tokens += v.tokens
                if v.score >= thresh:
                    kept_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
            else:
                kept_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
            raw_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            pbar.update(task, advance=1)

    stats = {
        "recipe": recipe.name,
        "requested": args.n,
        "kept": kept,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "total_tokens": total_tokens,
        "threshold": thresh,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    console.print(stats)
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    load_dotenv()
    src = Path(args.input)
    jsonl = src / "kept.jsonl" if src.is_dir() else src
    arrow_dir = src.parent / f"{src.name}-arrow" if src.is_dir() else src.with_suffix(".arrow")
    to_arrow(jsonl, arrow_dir)
    url = publish(arrow_dir, args.repo, private=args.private)
    print(f"published: {url}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mimo-synth")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate + verify samples")
    g.add_argument("--recipe", required=True, choices=["instruct", "code", "conversation"])
    g.add_argument("--n", type=int, required=True)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--threshold", type=int, default=4, help="keep samples scored >= this (1-5)")
    g.add_argument("--no-verify", action="store_true")
    g.add_argument("--out", default="runs/job")
    g.set_defaults(func=cmd_generate)

    pub = sub.add_parser("publish", help="push dataset to HuggingFace Hub")
    pub.add_argument("--input", required=True, help="run dir or .jsonl file")
    pub.add_argument("--repo", required=True, help="HF dataset repo id, e.g. user/name")
    pub.add_argument("--private", action="store_true")
    pub.set_defaults(func=cmd_publish)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
