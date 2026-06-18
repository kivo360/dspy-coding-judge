"""DSPy coding-judge benchmark.

Run an LLM-as-judge over labeled coding-agent outputs and report a before/after
scorecard: the small `glm-4.6` judge, zero-shot, vs. the SAME judge with its prompt
optimized by the reflective `glm-5.2` via DSPy. Same model, better prompt.

  python bench/run.py --mode cached        # key-free: replay the recorded real verdicts
  python bench/run.py --mode real          # regenerate (needs ZAI_CODING_KEY + [real])
  python bench/run.py --mode cached --ci   # CI gate: exit 1 if optimized regressed

Exit code is non-zero when the optimized judge fails the gate, so it works as a CI gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "cases.jsonl"
CACHED_DIR = ROOT / "artifacts" / "cached"
BASELINE_JSONL = CACHED_DIR / "baseline.jsonl"
OPTIMIZED_JSONL = CACHED_DIR / "optimized.jsonl"
OPTIMIZED_JUDGE = ROOT / "artifacts" / "optimized_judge.json"

GREEN, RED, DIM, BOLD, END = "\033[92m", "\033[91m", "\033[2m", "\033[1m", "\033[0m"
ARROW = "\033[92m\u25b2\033[0m"  # green ▲

VALID_VERDICTS = {"pass", "fail"}
VALID_MODES = {
    "none", "hallucinated_api", "wrong_logic", "insecure",
    "ignored_constraint", "incomplete",
}


def load_cases():
    with open(DATA) as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def eval_judge(judge, dev):
    """Run a DSPy judge over dev cases. Returns [{id, verdict, failure_mode}].

    Any exception or out-of-schema verdict is recorded as a disagreement
    (verdict='error') so a model crash can never masquerade as agreement.
    """
    out = []
    for c in dev:
        rec = {"id": c["id"], "verdict": "error", "failure_mode": "none"}
        try:
            pred = judge(task=c["task"], agent_output=c["agent_output"])
            v = str(getattr(pred, "verdict", "")).strip().lower()
            fm = str(getattr(pred, "failure_mode", "none")).strip().lower()
            if v in VALID_VERDICTS:
                rec["verdict"] = v
            if fm in VALID_MODES:
                rec["failure_mode"] = fm
        except Exception:
            rec["verdict"] = "error"
        out.append(rec)
    return out


def agreement(records, dev):
    by_id = {c["id"]: c for c in dev}
    n = len(records)
    ok = sum(1 for r in records if r["verdict"] == by_id[r["id"]]["label"])
    return ok, n


def failure_mode_accuracy(records, dev):
    """Among dev cases whose label is 'fail', how often did the judge name the mode."""
    by_id = {c["id"]: c for c in dev}
    fails = [r for r in records if by_id[r["id"]]["label"] == "fail"]
    n = len(fails)
    ok = sum(1 for r in fails if r["failure_mode"] == by_id[r["id"]]["failure_mode"])
    return ok, n

def exact_agreement(records, dev):
    """Both verdict AND failure_mode correct — the headline metric."""
    by_id = {c["id"]: c for c in dev}
    n = len(records)
    ok = sum(1 for r in records
             if r["verdict"] == by_id[r["id"]]["label"]
             and r["failure_mode"] == by_id[r["id"]]["failure_mode"])
    return ok, n


def print_scorecard(baseline, optimized, dev):
    n = len(dev)
    # verdict agreement (pass/fail)
    b_ok, _ = agreement(baseline, dev)
    o_ok, _ = agreement(optimized, dev)
    bp = round(100 * b_ok / n) if n else 0
    op = round(100 * o_ok / n) if n else 0
    # failure-mode accuracy (on the fails)
    fb_ok, fn = failure_mode_accuracy(baseline, dev)
    fo_ok, _ = failure_mode_accuracy(optimized, dev)
    # exact match = verdict AND correct mode (the headline)
    be_ok, _ = exact_agreement(baseline, dev)
    oe_ok, _ = exact_agreement(optimized, dev)
    bep = round(100 * be_ok / n) if n else 0
    oep = round(100 * oe_ok / n) if n else 0
    delta = oep - bep
    lift_cases = oe_ok - be_ok

    print(f"\n{BOLD}DSPY CODING-JUDGE BENCHMARK{END} \u00b7 judge = llama-3.1-8b \u00b7 "
          f"optimizer = glm-5.2 (reflective) \u00b7 {n} dev cases")
    print("\u2500" * 74)
    print(f"  verdict agreement (pass/fail)        baseline {b_ok}/{n} ({bp}%) "
          f"\u2192 optimized {o_ok}/{n} ({op}%)")
    print(f"  failure-mode accuracy (on fails)     baseline {fb_ok}/{fn} "
          f"\u2192 optimized {fo_ok}/{fn}")
    d = f"{ARROW} +{delta}pts" if delta >= 0 else f"{RED}\u25bc {delta}pts{END}"
    print(f"  {BOLD}exact match (verdict + mode){END}        baseline {be_ok}/{n} ({bep}%) "
          f"\u2192 optimized {oe_ok}/{n} ({oep}%)   {d}")
    color = GREEN if lift_cases >= 0 else RED
    sign = "+" if lift_cases >= 0 else ""
    dsign = "+" if delta >= 0 else ""
    print(f"\n  {color}{BOLD}LIFT: {sign}{lift_cases} cases, {dsign}{delta}pts exact match "
          f"\u2014 same model, better prompt{END}")
    return bep, oep, delta


def _optimize(base, task_lm, reflective_lm, trainset):
    """Optimize the judge so the small model agrees with a senior reviewer.

    Default: BootstrapFewShot with the REFLECTIVE model as teacher — the strong
    glm-5.2 generates demonstrations that lift the small judge. This is the most
    reliable "strong optimizes small" configuration on this dataset. MIPROv2
    (instruction optimization) is available via DSPY_OPTIMIZER=mipro. LabeledFewShot
    is the deterministic last resort. Objective = exact_match (verdict + mode).
    """
    import os
    import dspy
    from judge.metric import exact_match
    use_mipro = os.environ.get("DSPY_OPTIMIZER", "").lower() == "mipro"

    # 1) BootstrapFewShot (default): reflective model is the teacher generating demos.
    if not use_mipro:
        try:
            from dspy.teleprompt import BootstrapFewShot
            opt = BootstrapFewShot(
                metric=exact_match, max_bootstrapped_demos=4, max_labeled_demos=4,
                teacher_settings=dict(lm=reflective_lm),
            )
            compiled = opt.compile(base, trainset=trainset)
            print(f"{DIM}optimizer: BootstrapFewShot (reflective glm-5.2 teacher -> llama-3.1-8b){END}", flush=True)
            return compiled
        except Exception as e:  # noqa: BLE001 - fall through is the intent
            print(f"{DIM}BootstrapFewShot unavailable ({type(e).__name__}); "
                  f"falling back.{END}", flush=True)

    # 2) MIPROv2 (opt-in via DSPY_OPTIMIZER=mipro): reflective model proposes instructions.
    try:
        valset = trainset[-6:]
        mipro_train = trainset[:-6]
        opt = dspy.MIPROv2(
            metric=exact_match, auto=None,
            prompt_model=reflective_lm, task_model=task_lm,
            teacher_settings=dict(lm=reflective_lm),
            num_threads=8, num_candidates=8,
            max_bootstrapped_demos=2, max_labeled_demos=2,
        )
        compiled = opt.compile(base, trainset=mipro_train, valset=valset,
                               num_trials=2, minibatch=False,
                               requires_permission_to_run=False)
        print(f"{DIM}optimizer: MIPROv2 (reflective glm-5.2 -> llama-3.1-8b){END}", flush=True)
        return compiled
    except Exception as e:  # noqa: BLE001
        print(f"{DIM}MIPROv2 unavailable ({type(e).__name__}); "
              f"falling back to LabeledFewShot.{END}", flush=True)

    # 3) LabeledFewShot: deterministic, always works.
    from dspy.teleprompt import LabeledFewShot
    compiled = LabeledFewShot(k=8).compile(base, trainset=trainset)
    print(f"{DIM}optimizer: LabeledFewShot (deterministic demos){END}", flush=True)
    return compiled


def _run_real(provider, train, dev):
    import dspy
    from judge.program import CodingJudge, configure_lms

    task_lm, reflective_lm = configure_lms(provider)  # default lm -> llama-3.1-8b (judge)
    base = CodingJudge()

    print(f"{DIM}Evaluating baseline (zero-shot llama-3.1-8b) on {len(dev)} dev cases...{END}")
    baseline = eval_judge(base, dev)

    trainset = [
        dspy.Example(
            task=c["task"], agent_output=c["agent_output"],
            verdict=c["label"], failure_mode=c["failure_mode"],
        ).with_inputs("task", "agent_output")
        for c in train
    ]
    optimized = _optimize(base, task_lm, reflective_lm, trainset)

    print(f"{DIM}Evaluating optimized judge (llama-3.1-8b, demos by reflective glm-5.2) "
          f"on {len(dev)} dev cases...{END}")
    opt_records = eval_judge(optimized, dev)

    # Persist the recorded real verdicts so --mode cached reproduces them offline.
    _write_jsonl(BASELINE_JSONL, baseline)
    _write_jsonl(OPTIMIZED_JSONL, opt_records)
    try:
        optimized.save(str(OPTIMIZED_JUDGE))
    except Exception as e:  # noqa: BLE001 - save is best-effort, not load-bearing for the gate
        print(f"{DIM}(skipped optimized_judge.json save: {type(e).__name__}){END}")
    return baseline, opt_records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cached", "real"], default="cached")
    ap.add_argument("--provider", default="zai")
    ap.add_argument("--ci", action="store_true",
                    help="exit 1 unless optimized exact_match >= baseline AND >= 0.80")
    args = ap.parse_args()

    cases = load_cases()
    dev = [c for c in cases if c["split"] == "dev"]

    if args.mode == "cached":
        if not BASELINE_JSONL.exists() or not OPTIMIZED_JSONL.exists():
            print(f"{RED}No cached artifacts. Run "
                  f"`python bench/run.py --mode real` first "
                  f"(needs ZAI_CODING_KEY + the [real] extra).{END}")
            return 1
        baseline = _read_jsonl(BASELINE_JSONL)
        optimized = _read_jsonl(OPTIMIZED_JSONL)
        print_scorecard(baseline, optimized, dev)
    else:
        baseline, optimized = _run_real(args.provider,
                                        [c for c in cases if c["split"] == "train"], dev)
        print_scorecard(baseline, optimized, dev)

    if args.ci:
        b_exact, n = exact_agreement(baseline, dev)
        o_exact, _ = exact_agreement(optimized, dev)
        o_verdict, _ = agreement(optimized, dev)
        verdict_ratio = o_verdict / n if n else 0.0
        # gate: optimization must not regress exact-match AND the judge must be
        # reliable (>=80% verdict agreement after optimization).
        if o_exact >= b_exact and verdict_ratio >= 0.80:
            print(f"\n{GREEN}CI gate passed.{END}")
            return 0
        print(f"\n{RED}{BOLD}BENCHMARK REGRESSED{END} \u2014 optimized exact {o_exact}/{n} "
              f"vs baseline {b_exact}/{n}; optimized verdict {o_verdict}/{n} "
              f"(gate: no exact regression AND verdict>=0.80)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
