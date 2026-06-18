#!/usr/bin/env bash
# The 30-second "wow": a small model judge, its prompt optimized by a bigger
# reflective model via DSPy — watch agreement on the same model go up. No API key.
set -euo pipefail
cd "$(dirname "$0")/.."

echo " DSPy-optimized LLM-judge (cached replay of the real run):"
echo "   the llama-3.1-8b judge, zero-shot vs. optimized by reflective glm-5.2."
echo "════════════════════════════════════════════════════════════════"
python3 bench/run.py --mode cached

echo
echo "Same model. Better prompt. That lift is the whole point."
echo
echo "Regenerate it for real (needs OPENROUTER_API_KEY + ZAI_CODING_KEY + the [real] extra):"
echo "  uv pip install -e \".[real]\" && python bench/run.py --mode real"
