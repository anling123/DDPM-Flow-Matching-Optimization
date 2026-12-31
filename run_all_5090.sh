#!/usr/bin/env bash
set -euo pipefail

# One-click runner for RTX 5090 server (supports --preflight, --smoke, --2d-only, --fmnist-only, --overwrite)
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results}"

MODE="all"
EXTRA_FLAGS=""

for arg in "$@"; do
  case "${arg}" in
    --preflight)   MODE="preflight" ;;
    --smoke)       MODE="smoke" ;;
    --2d-only)     MODE="2d" ;;
    --fmnist-only) MODE="fmnist" ;;
    --overwrite)   EXTRA_FLAGS="--overwrite" ;;
    -h|--help)
      echo "Usage: bash run_all_5090.sh [--preflight | --smoke | --2d-only | --fmnist-only] [--overwrite]"
      exit 0
      ;;
    *)
      echo "Unknown argument: ${arg}"
      exit 1
      ;;
  esac
done

echo "================================================================"
echo " DDPM vs. Flow Matching (OT-CFM Optimization) Pipeline"
echo " Mode: ${MODE} | Python: ${PYTHON} | Out: ${OUT_DIR}"
echo " Started at: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "================================================================"

if [[ "${MODE}" == "preflight" ]]; then
  "${PYTHON}" scripts/preflight.py --data-dir "${DATA_DIR}" --out-dir "${OUT_DIR}"
  exit 0
fi

if [[ "${MODE}" == "smoke" ]]; then
  SMOKE_OUT="${PROJECT_DIR}/results_smoke"
  "${PYTHON}" scripts/preflight.py --data-dir "${DATA_DIR}" --out-dir "${SMOKE_OUT}"
  "${PYTHON}" scripts/train_eval_2d.py --smoke --out-dir "${SMOKE_OUT}" --overwrite
  "${PYTHON}" scripts/train_classifier_fmnist.py --data-dir "${DATA_DIR}" --out-dir "${SMOKE_OUT}" --epochs 2 --overwrite
  "${PYTHON}" scripts/train_eval_fmnist.py --data-dir "${DATA_DIR}" --out-dir "${SMOKE_OUT}" \
    --methods ddpm cfm_ot_logitnorm --seeds 42 --epochs 1 --n-eval 256 --overwrite
  if "${PLOT_PYTHON:-${PYTHON}}" -c "import matplotlib" >/dev/null 2>&1; then
    "${PLOT_PYTHON:-${PYTHON}}" scripts/summarize_and_plot.py --out-dir "${SMOKE_OUT}"
  else
    echo "[INFO] matplotlib not installed in ${PLOT_PYTHON:-${PYTHON}}; skipping plotting on server."
  fi
  "${PYTHON}" scripts/pack_results.py --results-dir "${SMOKE_OUT}" --output "${PROJECT_DIR}/results_smoke_bundle.tar.gz"
  echo "[SMOKE TEST PASSED]"
  exit 0
fi

# Always run a quick preflight first
"${PYTHON}" scripts/preflight.py --data-dir "${DATA_DIR}" --out-dir "${OUT_DIR}"

if [[ "${MODE}" == "all" || "${MODE}" == "2d" ]]; then
  echo ""
  echo ">>> [Stage 1/4] Experiment 1: 2D Synthetic Distributions (3 seeds, 5 methods) ..."
  "${PYTHON}" scripts/train_eval_2d.py --config configs/toy2d.json --out-dir "${OUT_DIR}" ${EXTRA_FLAGS}
fi

if [[ "${MODE}" == "all" || "${MODE}" == "fmnist" ]]; then
  echo ""
  echo ">>> [Stage 2/4] Preparing Frozen Fashion-MNIST FeatureNet for FID/KID ..."
  "${PYTHON}" scripts/train_classifier_fmnist.py --config configs/fashion_mnist.json --data-dir "${DATA_DIR}" --out-dir "${OUT_DIR}" ${EXTRA_FLAGS}

  echo ""
  echo ">>> [Stage 3/4] Experiment 2: Fashion-MNIST (3 seeds, 4 methods, full NFE matrix) ..."
  "${PYTHON}" scripts/train_eval_fmnist.py --config configs/fashion_mnist.json --data-dir "${DATA_DIR}" --out-dir "${OUT_DIR}" ${EXTRA_FLAGS}
fi

echo ""
echo ">>> [Stage 4/4] Aggregating raw logs -> tables & figures, and packing results_bundle.tar.gz ..."
if "${PLOT_PYTHON:-${PYTHON}}" -c "import matplotlib" >/dev/null 2>&1; then
  "${PLOT_PYTHON:-${PYTHON}}" scripts/summarize_and_plot.py --out-dir "${OUT_DIR}"
else
  echo "[INFO] matplotlib not installed in ${PLOT_PYTHON:-${PYTHON}}; packing raw logs/artifacts for plotting."
fi
"${PYTHON}" scripts/pack_results.py --results-dir "${OUT_DIR}" --output "${PROJECT_DIR}/results_bundle.tar.gz"

echo "================================================================"
echo " ALL DONE at: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo " Transfer this compact file back to your local folder:"
echo "   ${PROJECT_DIR}/results_bundle.tar.gz"
echo "================================================================"
