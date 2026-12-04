#!/usr/bin/env bash
#SBATCH --job-name=gdn-fpga-power
#SBATCH --gres=gpu:1,fpga:u55c:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#
# Paired latency and power benchmark: the U55C and the GPU decode the same token
# stream from the same 4096-token post-prefill state (60 s idle, 30 s warm-up,
# three 60 s intervals each), with board power sampled every second. Submit
# from the repository root with the image built by `make run_hw`:
#
#   XCLBIN=<gdn_forward.xclbin> MODEL_DIR=<checkpoint snapshot> \
#       sbatch scripts/slurm_fpga_tpot_power.sh
#
# GPU_DTYPE=float32 (default) or bfloat16 selects the GPU baseline precision;
# PERF_ROOT keeps the outputs of different runs apart. Optional: WEIGHTS,
# WIKITEXT, PYTHON_BIN, and XCLBIN_SHA256 / WEIGHTS_SHA256 to check the files.

set -euo pipefail
set -o pipefail

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
DIAG="$REPO/c_impl/diagnostics/fpga_eval_power"
RAW="${PERF_ROOT:-$REPO/results/performance}"
GPU_DTYPE="${GPU_DTYPE:-float32}"
PY="${PYTHON_BIN:-python3}"
MODEL="${MODEL_DIR:?set MODEL_DIR to a local snapshot of m-a-p/1.3B-100B-GatedDeltaNet-pure}"
XCLBIN="${XCLBIN:?set XCLBIN to the gdn_forward.xclbin that make run_hw built}"
WEIGHTS="${WEIGHTS:-$REPO/c_impl/artifacts/gdn-1.3b-bf16w.gdnw}"
WIKITEXT="${WIKITEXT:-$REPO/c_impl/fixtures_full/wikitext.gdnreq}"
LIVE="$DIAG/power-${SLURM_JOB_ID}.live.log"
EXIT_MARKER="$DIAG/power-${SLURM_JOB_ID}.exit"

mkdir -p "$DIAG" "$RAW/fixture"
exec > >(tee -a "$LIVE") 2>&1

fpga_sampler=""
gpu_sampler=""
cleanup() {
    rc=$?
    trap - EXIT
    touch "$RAW/fpga_power.stop" "$RAW/gpu_power.stop"
    for pid in "$fpga_sampler" "$gpu_sampler"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            wait "$pid" 2>/dev/null || true
        fi
    done
    printf '%s\n' "$rc" > "$EXIT_MARKER"
    echo "POWER_EXIT_CODE=$rc end=$(date --iso-8601=seconds)"
    exit "$rc"
}
trap cleanup EXIT

set +u
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
set -u
export PYTHONPATH="$REPO/scripts:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="/tmp/${USER}-${SLURM_JOB_ID}/triton"
mkdir -p "$TRITON_CACHE_DIR"

cd "$REPO"
echo "node=$(hostname -s) job=$SLURM_JOB_ID start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
mapfile -t u55c_cards < <(
    xbutil examine 2>/dev/null |
        grep -i 'xilinx_u55c' |
        grep -oE '\[[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9]\]' |
        tr -d '[]' |
        sort -u
)
if [[ "${#u55c_cards[@]}" -ne 1 ]]; then
    echo "FATAL: expected exactly one allocated U55C, found ${#u55c_cards[@]}" >&2
    exit 2
fi
BDF="${u55c_cards[0]}"
echo "fpga_bdf=$BDF"

test -s "$XCLBIN" && test -s "$WEIGHTS"
XCLBIN_ACTUAL="$(sha256sum "$XCLBIN" | awk '{print $1}')"
echo "xclbin=$XCLBIN sha256=$XCLBIN_ACTUAL gpu_dtype=$GPU_DTYPE perf_root=$RAW"
echo "weights=$WEIGHTS sha256=$(sha256sum "$WEIGHTS" | awk '{print $1}')"
if [[ -n "${XCLBIN_SHA256:-}" ]]; then
    test "$XCLBIN_ACTUAL" = "$XCLBIN_SHA256"
fi
if [[ -n "${WEIGHTS_SHA256:-}" ]]; then
    test "$(sha256sum "$WEIGHTS" | awk '{print $1}')" = "$WEIGHTS_SHA256"
fi
# Build the host program on this node, from this tree.
make -C c_impl host

echo "[fixture] deterministic 4K prompt and teacher stream"
"$PY" scripts/prepare_steady_decode_fixture.py \
    --fixture "$WIKITEXT" --output-dir "$RAW/fixture"
"$PY" scripts/export_fpga_handoff_state.py \
    --model "$MODEL" --tokens "$RAW/fixture/prompt_4096.tokens" \
    --output "$RAW/fixture/prompt_4096.gdnstate" \
    --metadata "$RAW/fixture/prompt_4096.state.json"

echo "[benchmark] U55C idle, warmup, and three active intervals"
rm -f "$RAW/fpga_power.stop"
"$PY" scripts/sample_device_power.py --device fpga --fpga-bdf "$BDF" \
    --period 1.0 \
    --output "$RAW/fpga_power.jsonl" --stop-file "$RAW/fpga_power.stop" &
fpga_sampler=$!
c_impl/host.exe "$XCLBIN" "$WEIGHTS" c_impl/fixtures_decode/decode.gdnreq \
    "$RAW/fpga_timing.json" "$BDF" --decode \
    --decode-from-state "$RAW/fixture/prompt_4096.gdnstate" \
    --benchmark-tokens "$RAW/fixture/fpga_stream_4097.tokens" \
    --benchmark-idle-seconds 60 --benchmark-warmup-seconds 30 \
    --benchmark-interval-seconds 60 --benchmark-intervals 3
touch "$RAW/fpga_power.stop"
wait "$fpga_sampler"
fpga_sampler=""
echo "[clock] programmed kernel clock, read back from the card"
xbutil examine --device "$BDF" --report platform 2>/dev/null | grep -A4 "^Clocks" | tee "$RAW/fpga_clocks.txt"

echo "[benchmark] A100 ${GPU_DTYPE} eager idle, warmup, and three active intervals"
rm -f "$RAW/gpu_power.stop"
"$PY" scripts/sample_device_power.py --device gpu \
    --period 1.0 \
    --output "$RAW/gpu_power.jsonl" --stop-file "$RAW/gpu_power.stop" &
gpu_sampler=$!
"$PY" scripts/benchmark_gpu_fp32.py \
    --model "$MODEL" \
    --prompt-tokens "$RAW/fixture/prompt_4096.tokens" \
    --teacher-tokens "$RAW/fixture/teacher_4096.tokens" \
    --output "$RAW/gpu_timing.json" \
    --dtype "$GPU_DTYPE" \
    --idle-seconds 60 --warmup-seconds 30 \
    --interval-seconds 60 --intervals 3
touch "$RAW/gpu_power.stop"
wait "$gpu_sampler"
gpu_sampler=""

"$PY" scripts/aggregate_power_eval.py \
    --fpga-timing "$RAW/fpga_timing.json" \
    --fpga-power "$RAW/fpga_power.jsonl" \
    --gpu-timing "$RAW/gpu_timing.json" \
    --gpu-power "$RAW/gpu_power.jsonl" \
    --output-json "$RAW/comparison.json" \
    --output-csv "$RAW/comparison.csv"

echo "FPGA_GPU_POWER_EVAL_COMPLETE $(date --iso-8601=seconds)"
