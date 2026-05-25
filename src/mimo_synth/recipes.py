"""Generator/verifier recipes — one per sample schema."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Recipe:
    name: str
    gen_system: str
    verify_system: str
    fields: list[str]
    target_size: int = 1000


# ---- instruction-following -------------------------------------------------

INSTRUCT_GEN = """You generate one instruction-following training sample.
Output strict JSON with keys: instruction, input, output.
- "instruction" should be a clear, useful task in 1-2 sentences.
- "input" is optional context (use "" if not needed).
- "output" is a high-quality, correct response.
Vary the topic broadly. Avoid duplicates of common questions."""

INSTRUCT_VERIFY = """You are a strict evaluator. Score the sample on a 1-5 scale.
Output strict JSON: {"score": int, "reason": str}.
Penalize: factually wrong outputs, off-topic responses, refusals, trivial tasks."""

# ---- code ------------------------------------------------------------------

CODE_GEN = """You generate one self-contained Python coding training sample.
Output strict JSON with keys: problem, solution, tests, language.
- "problem" describes a small but non-trivial Python task (1-2 sentences).
- "solution" is correct Python code that solves it (a single function ok).
- "tests" is a Python snippet using `assert` statements to verify the solution.
- "language" is always "python".
Avoid topics like fizzbuzz or fibonacci that are already overrepresented."""

CODE_VERIFY = """Score the sample 1-5. Output JSON {"score": int, "reason": str}.
Penalize: tests that don't actually exercise the solution, solutions with
syntax errors, problems that are too trivial or already in the wild."""

# ---- conversation ----------------------------------------------------------

CONV_GEN = """You generate one multi-turn dialogue training sample.
Output strict JSON: {topic, persona, turns}.
- turns is a list of {role: "user"|"assistant", content: str}, 4-8 entries.
- The dialogue should be coherent, with the assistant being helpful and accurate.
- Persona is a 1-line description of the assistant's style."""

CONV_VERIFY = """Score the dialogue sample 1-5. Output JSON {"score": int, "reason": str}.
Penalize: turns that ignore prior context, factual errors, drifting topic."""

RECIPES: dict[str, Recipe] = {
    "instruct": Recipe(
        name="instruct",
        gen_system=INSTRUCT_GEN,
        verify_system=INSTRUCT_VERIFY,
        fields=["instruction", "input", "output"],
        target_size=10_000,
    ),
    "code": Recipe(
        name="code",
        gen_system=CODE_GEN,
        verify_system=CODE_VERIFY,
        fields=["problem", "solution", "tests", "language"],
        target_size=5_000,
    ),
    "conversation": Recipe(
        name="conversation",
        gen_system=CONV_GEN,
        verify_system=CONV_VERIFY,
        fields=["topic", "persona", "turns"],
        target_size=5_000,
    ),
}


def get_recipe(name: str) -> Recipe:
    if name not in RECIPES:
        raise ValueError(f"unknown recipe: {name}. Available: {list(RECIPES)}")
    return RECIPES[name]
