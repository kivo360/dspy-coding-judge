"""The judge module + an LM factory.

Two-model design (DSPy's flagship pattern):
  * task_lm       = glm-4.6  — the small/cheap model the judge actually RUNS on.
  * reflective_lm = glm-5.2  — the strong model the optimizer uses to PROPOSE
                               instructions / demos for the small model.

Both go through the z.ai OpenAI-compatible endpoint (verified working in the sibling
`cautious-email-triage` demo). The before/after isolates *prompt* quality because the
optimized judge runs on the SAME small model as the baseline.
"""
import os

import dspy

from judge.signature import JudgeCodingOutput


class CodingJudge(dspy.Module):
    def __init__(self):
        super().__init__()
        self.judge = dspy.ChainOfThought(JudgeCodingOutput)

    def forward(self, task, agent_output):
        return self.judge(task=task, agent_output=agent_output)


def configure_lms(provider: str = "cross"):
    """Return (task_lm, reflective_lm) and set the default LM to the small task model.

    Two-model, two-provider design (DSPy's flagship "strong optimizes small" pattern):
      * task_lm       = Llama-3.1-8B-Instruct via OpenRouter — a small OPEN model the judge
                        runs on. It is a genuinely weaker zero-shot judge, so optimization has
                        real headroom (proprietary models like GLM-4.6 already saturate).
      * reflective_lm = glm-5.2 via z.ai — the strong model the optimizer uses to PROPOSE
                        instructions and demos for the small model.
    """
    or_key = os.environ.get("OPENROUTER_API_KEY")
    zai_key = os.environ.get("ZAI_CODING_KEY")
    if not or_key:
        raise SystemExit("OPENROUTER_API_KEY not set — needed for the judge model (--mode real)")
    if not zai_key:
        raise SystemExit("ZAI_CODING_KEY not set — needed for the reflective optimizer (--mode real)")

    task_lm = dspy.LM(
        "openrouter/meta-llama/llama-3.1-8b-instruct",
        api_key=or_key,
        temperature=0.0,
        max_tokens=1000,
        model_type="chat",
        cache=False,  # disable DSPy disk cache so --mode real is genuinely fresh
    )
    zai_base = "https://api.z.ai/api/coding/paas/v4"
    reflective_lm = dspy.LM(
        "openai/glm-5.2",
        api_base=zai_base,
        api_key=zai_key,
        temperature=1.0,
        max_tokens=2000,
        model_type="chat",
        cache=False,
    )
    dspy.configure(lm=task_lm)  # the judge runs on the small model by default
    return task_lm, reflective_lm
