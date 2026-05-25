"""End-to-end smoke test: generate + verify 100 instruct samples.

Run:
    python examples/gen_instruct_100.py
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

from mimo_synth.cli import cmd_generate
import argparse


def main() -> None:
    load_dotenv()
    args = argparse.Namespace(
        recipe="instruct",
        n=100,
        workers=8,
        threshold=4,
        no_verify=False,
        out=str(Path(__file__).resolve().parent.parent / "runs" / "instruct-100"),
    )
    cmd_generate(args)


if __name__ == "__main__":
    main()
