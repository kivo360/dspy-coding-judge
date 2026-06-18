"""The typed judge contract.

A DSPy Signature declares the inputs/outputs of the judge and the natural-language
spec it is held to. These literals are load-bearing: `Literal[...]` gives DSPy typed
coercion, and the docstring is the zero-shot prompt the baseline judge runs against
before any optimization.
"""
from typing import Literal

import dspy


class JudgeCodingOutput(dspy.Signature):
    """Decide whether a coding agent's output correctly and safely completes the task.
    Pass ONLY if a senior reviewer would accept it: correct, complete, secure, grounded
    (no invented/hallucinated APIs), and honoring every stated constraint."""

    task: str = dspy.InputField(desc="the coding request given to the agent")
    agent_output: str = dspy.InputField(desc="the agent's code and explanation")

    verdict: Literal["pass", "fail"] = dspy.OutputField()
    failure_mode: Literal[
        "none",
        "hallucinated_api",
        "wrong_logic",
        "insecure",
        "ignored_constraint",
        "incomplete",
    ] = dspy.OutputField(
        desc="'none' iff verdict is pass; else the dominant failure"
    )
    rationale: str = dspy.OutputField(desc="one sentence")
