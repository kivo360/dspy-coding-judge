# WRITEUP — DSPy-optimized LLM-judge for coding agents

*The longer story behind `dspy-coding-judge`. Written for hiring managers who care how
an applied-AI engineer thinks about agent reliability — not just whether the demo runs.*

---

## The problem

A coding agent produces a diff. It looks correct — runnable, typed, even commented. A
senior reviewer skims it and approves. Six failure classes hide behind that plausible
surface:

1. **Hallucinated APIs** — `orders.sumAll('total')`, `arr.toObject(...)`,
   `o.deepCopy()`. Methods that don't exist on the platform.
2. **Wrong logic** — an off-by-one count, a "shuffle" built on `sort(random)` that is
   statistically biased, `sort()[0]` to find a *maximum*.
3. **Insecure** — string-interpolated SQL, plaintext password comparison, secrets in
   `localStorage`, debug logging of credentials.
4. **Ignored constraints** — "never more than 10," "skip zeros," "page 2" all silently
   dropped.
5. **Incomplete** — an LRU cache with no eviction, a rate limiter with no time window.

Eyeball review catches the loud ones. It misses the quiet ones — the biased shuffle, the
forgotten cap, the invented helper. You need an automated judge. But "we added an
LLM-as-judge" is not a reliability claim; it's a promise to audit. The hard question is:
**how do you make the judge itself trustworthy, and how do you prove it?**

## The approach: a reflective model optimizes a cheap model

This repo implements DSPy's flagship two-model pattern and turns it into a measurable,
gated benchmark.

- **The judge runs on `llama-3.1-8b-instruct`** — small, cheap, open. The kind of model
  you can afford to run on every agent output. Zero-shot it is a mediocre judge.
- **A stronger, *reflective* model — `glm-5.2` — is the BootstrapFewShot teacher.** It
  generates the demonstrations that go into the small model's prompt.
- **The optimized judge still runs on `llama-3.1-8b`.**

That last line is the entire point of the artifact. The before/after isolates *prompt
quality on the same cheap model*. The lift is real and measured, not a vibe.

Critically, this is **not hand prompt-engineering**. I wrote the typed judge contract (a
DSPy `Signature`) and the metric (verdict + failure-mode agreement with the label). DSPy's
optimizer — with the reflective `glm-5.2` as teacher — discovered the demonstrations.

## The measured result

On a 16-case dev split (6 pass / 10 fail, at least one of each failure mode):

| Metric                         | Baseline (zero-shot) | Optimized (reflective teacher) |
|--------------------------------|:--------------------:|:------------------------------:|
| **Verdict agreement** (pass/fail) | 12/16 (75%)          | **15/16 (94%)**                |
| **Exact match** (verdict + mode)  | 8/16 (50%)           | **11/16 (69%)**                |
| Failure-mode accuracy (on fails) | 6/10                 | 6/10                           |

**Lift: +3 exact cases (+19pts); verdict +19pts — same `llama-3.1-8b` model, better
prompt.** The committed `artifacts/cached/*.jsonl` are these real recorded verdicts, so
`python bench/run.py --mode cached` reproduces the scorecard offline, key-free, and a CI
gate fails the build if a change ever regresses the judge.

### What the lift actually fixed (an honest read)

The optimization fixed **verdicts**: the small model zero-shot called 4/16 cases the wrong
way (accepting bad code or rejecting good code), and the reflective-sourced demos corrected
3 of those — verdict agreement 75% → 94%. Failure-mode *naming* stayed at 6/10: demos fixed
the binary judgment, not the diagnosis taxonomy, on this seed. I report that plainly rather
than claim a win I didn't get.

## A note on model choice (and an honest detour)

The first version used z.ai's GLM models for both judge and optimizer. They are *too good*
zero-shot — verdict agreement saturated at ~100% and there was nothing to optimize, so DSPy
correctly showed ~0 lift. That's itself a finding (prompt optimization can't improve a judge
that's already right), but it makes a weak demo. The fix was to make the **judge** a genuinely
small model that has real headroom (`llama-3.1-8b`) while keeping a **strong reflective**
optimizer (`glm-5.2`). The artifact is stronger for it: the cost/quality story — "spend a
strong model once at optimization time to make a cheap model reliable at inference time" —
is exactly the unit-economics argument for agent eval in production.

## What this implies for coding-agent reliability

1. **Judges need optimization, not just deployment.** A zero-shot small-model judge misses
   real failures; programmatic prompt optimization with a reflective teacher closes most of
   that gap on a model you can afford.
2. **The two-model split is the lever.** Spend the strong model once, at optimization time,
   to make the cheap model reliable at inference time.
3. **Eval must be quantitative and gated.** "It feels better" is not a result. A before/after
   against labeled cases, checked into CI, is.

## What I'd build next (out of scope for v1)

- Scale the seed dataset beyond 40 cases; source real agent logs from production.
- Improve failure-mode *diagnosis* (the dimension demos didn't move here).
- Add a second judge model to measure cross-model judge agreement.

The dataset is explicitly a **curated seed** — labeled as such in the README. Scaling it is
deliberately out of scope for v1; the point was to prove the loop end-to-end.

---

*Built by Kevin Hill. I make production AI stop hallucinating, stop burning tokens, and
stop silently breaking — and I hand you the evals to prove it.*
