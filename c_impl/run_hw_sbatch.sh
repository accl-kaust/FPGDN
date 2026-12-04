#!/bin/bash
#
# Submit the hardware flow to Slurm as two chained jobs: a build job (HLS
# synthesis, Vivado link, XCLBIN, host program) and an on-card job (the 8- and
# 64-token decode gates). `make run_hw` calls this script.
#
#   usage:  bash run_hw_sbatch.sh [TAG]
#   knobs:  JOBS HLS_FREQ LINK_FREQ VIVADO_SYNTH_JOBS VIVADO_IMPL_JOBS
#           build job:   BUILD_PARTITION BUILD_CONSTRAINT BUILD_EXCLUDE BUILD_NODE
#                        BUILD_EXCLUSIVE BUILD_CPUS BUILD_MEM BUILD_TIME
#           on-card job: ONCARD_PARTITION ONCARD_EXCLUDE ONCARD_NODE ONCARD_TIME
#                        SKIP_ONCARD
#   data:   WEIGHTS DECODE_STATE DECODE_FIXTURE DECODE_GOLDEN LOGITS_REFERENCE
#           GPU_LOGITS_REFERENCE
#           exported here and forwarded to make by the on-card job. The kernel
#           needs the packed-BF16 weight blob WEIGHTS=artifacts/gdn-1.3b-bf16w.gdnw;
#           it rejects the FP32 blob, and only after reading all 5.6 GB of it.
#
# Why two jobs: the link needs many cores and no card, and the card run needs one
# FPGA and few cores, so the two usually run in different Slurm partitions. The
# on-card job is chained with afterok: it starts only if the build succeeds and
# Slurm cancels it if the build fails.
#
# The build is staged on the build node's local disk. The source archive freezes
# the working tree at submission time, so a queued build cannot pick up later
# edits.

set -euo pipefail

C_IMPL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$C_IMPL"

# Submission works from any host with the Slurm client. Nothing here runs Vitis;
# that only happens inside the jobs.
SBATCH_BIN="${SBATCH_BIN:-$(command -v sbatch || true)}"
SQUEUE_BIN="${SQUEUE_BIN:-$(command -v squeue || true)}"
{ test -n "$SBATCH_BIN" && test -x "$SBATCH_BIN"; } || { echo "FATAL: sbatch not found; submit from a host with the Slurm client (or set SBATCH_BIN)" >&2; exit 2; }

TAG="${1:-hw_$(date +%Y%m%d_%H%M%S)_$$}"
[[ "$TAG" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'FATAL: invalid job tag'; exit 2; }
JOBS="${JOBS:-48}"
HLS_FREQ="${HLS_FREQ:-150}"
LINK_FREQ="${LINK_FREQ:-150}"
HW_CFG_TEMPLATE="${HW_CFG_TEMPLATE:-hw_f150.cfg}"
STATE_ADDRESS_GATE="${STATE_ADDRESS_GATE:-1}"
REQUIRE_EXACT_CLOCK="${REQUIRE_EXACT_CLOCK:-1}"
if [ "$HW_CFG_TEMPLATE" = hw_f150.cfg ] && [ "$LINK_FREQ" != 150 ]; then
    echo 'FATAL: hw_f150.cfg contains exact 150 MHz constraints; select a matching config for another clock.' >&2
    exit 2
fi
export HW_CFG_TEMPLATE STATE_ADDRESS_GATE REQUIRE_EXACT_CLOCK
VIVADO_SYNTH_JOBS="${VIVADO_SYNTH_JOBS:-16}"
VIVADO_IMPL_JOBS="${VIVADO_IMPL_JOBS:-8}"
# Build placement. The build node needs Vitis 2024.2 under /tools/Xilinx and the
# U55C platform under /opt/xilinx/platforms; the build job checks both and stops
# at once if either is missing, and it needs about 60 GiB free in /tmp.
#   BUILD_PARTITION  -> --partition   (default: the #SBATCH line in hw_build.slurm)
#   BUILD_CONSTRAINT -> --constraint  (for example a node feature for Vivado 2024.2)
#   BUILD_EXCLUDE    -> --exclude     (nodes without the toolchain or disk space)
#   BUILD_NODE       -> --nodelist    (pin the build to one node)
BUILD_PARTITION="${BUILD_PARTITION:-}"
BUILD_CONSTRAINT="${BUILD_CONSTRAINT:-}"
BUILD_EXCLUDE="${BUILD_EXCLUDE:-}"
BUILD_NODE="${BUILD_NODE:-}"
# BUILD_EXCLUSIVE=user passes --exclusive=user, so no other user's job shares the
# build node. Vivado's placement is deterministic for identical inputs on a quiet
# node; a link that shared its node with other jobs gave a different placement
# that missed 150 MHz by 0.045 ns.
BUILD_EXCLUSIVE="${BUILD_EXCLUSIVE:-}"
# BUILD_CPUS: the build job's CPU request. The link uses only a few cores on
# average and peaks at about 64-69 GB of memory, so a smaller request fits a busy
# node; JOBS stays as set (it names the build directory).
BUILD_CPUS="${BUILD_CPUS:-48}"
BUILD_MEM="${BUILD_MEM:-192G}"
BUILD_TIME="${BUILD_TIME:-2-00:00:00}"
# On-card placement. The card job runs the host program that the build job
# compiled, so it must run on a node with a compatible C++ runtime (libstdc++).
#   ONCARD_PARTITION -> --partition   (default: the #SBATCH line in hw_oncard.slurm)
#   ONCARD_EXCLUDE   -> --exclude
#   ONCARD_NODE      -> --nodelist
ONCARD_PARTITION="${ONCARD_PARTITION:-}"
ONCARD_EXCLUDE="${ONCARD_EXCLUDE:-}"
ONCARD_NODE="${ONCARD_NODE:-}"
ONCARD_TIME="${ONCARD_TIME:-4:00:00}"
WEIGHTS="${WEIGHTS:-artifacts/gdn-1.3b-bf16w.gdnw}"
DECODE_FIXTURE="${DECODE_FIXTURE:-fixtures_decode/decode.gdnreq}"
DECODE_STATE="${DECODE_STATE:-fixtures_decode/decode_ex0_native_bf16_product.gdnstate}"
DECODE_GOLDEN="${DECODE_GOLDEN:-results_decode_golden/decode_native_bf16_product.decode.json}"
# Diagnostic only, off by default: the hardware does not match the native C
# model bit for bit (the FPGA's exp/log1p cores may round the last bit
# differently from glibc), so this comparison is not a gate. Set
# LOGITS_REFERENCE=<file> to compare anyway when you change the arithmetic.
LOGITS_REFERENCE="${LOGITS_REFERENCE:-}"
GPU_LOGITS_REFERENCE="${GPU_LOGITS_REFERENCE:-artifacts/decode_native_bf16_product_64.gdnlog}"
export VIVADO_SYNTH_JOBS VIVADO_IMPL_JOBS WEIGHTS DECODE_STATE DECODE_GOLDEN DECODE_FIXTURE
export LOGITS_REFERENCE GPU_LOGITS_REFERENCE

DIAG="diagnostics/${TAG}"
mkdir -p diagnostics
mkdir "$DIAG"
printf '%s\n' "PENDING: Slurm build has not started; live tool output will replace this line after allocation." > "${DIAG}/build.live.log"

echo "tag        : ${TAG}"
echo "knobs      : JOBS=${JOBS} HLS_FREQ=${HLS_FREQ} LINK_FREQ=${LINK_FREQ}"
echo "vivado     : SYNTH_JOBS=${VIVADO_SYNTH_JOBS} IMPL_JOBS=${VIVADO_IMPL_JOBS}"
echo "partition  : ${BUILD_PARTITION:-<script default>} (build); ${ONCARD_PARTITION:-<script default>} (card)"
echo "constraint : ${BUILD_CONSTRAINT:-<none>}"
echo "exclude    : ${BUILD_EXCLUDE:-<none>} (build); ${ONCARD_EXCLUDE:-<none>} (card)"
echo "build node : ${BUILD_NODE:-scheduler-selected}"
echo "card node  : ${ONCARD_NODE:-scheduler-selected}"
echo "exclusive  : ${BUILD_EXCLUSIVE:-<shared node>}"
echo "allocation : ${BUILD_CPUS} CPUs, ${BUILD_MEM} (build)"
echo "weights    : ${WEIGHTS}"
echo "state      : ${DECODE_STATE}"
echo "golden     : ${DECODE_GOLDEN}"
echo "native ref : ${LOGITS_REFERENCE:-<disabled: diagnostic only>}"
echo "GPU ref    : ${GPU_LOGITS_REFERENCE}"
echo "diagnostics: ${C_IMPL}/${DIAG}"

if [ "${JOBS}" -gt 48 ]; then
    echo "FATAL: JOBS=${JOBS} exceeds the 48-CPU build allocation" >&2
    exit 2
fi
# LOGITS_REFERENCE is intentionally excluded from the required set: it is a
# diagnostic and defaults to empty. It is still checked when explicitly set.
for required in "${WEIGHTS}" "${DECODE_STATE}" "${DECODE_GOLDEN}" "${DECODE_FIXTURE}" \
                "${GPU_LOGITS_REFERENCE}"; do
    if [ ! -s "${required}" ]; then
        echo "FATAL: required all-BF16 validation artifact missing: ${required}" >&2
        exit 2
    fi
done
if [ -n "${LOGITS_REFERENCE}" ] && [ ! -s "${LOGITS_REFERENCE}" ]; then
    echo "FATAL: LOGITS_REFERENCE set but missing: ${LOGITS_REFERENCE}" >&2
    exit 2
fi

# Pre-flight: if the cluster limits FPGAs per user, a job that already holds a
# card (even an idle one) makes the on-card job wait. Say so now rather than
# letting the on-card job sit in the queue with an opaque reason.
held=""
if [ -n "$SQUEUE_BIN" ]; then
    held="$("$SQUEUE_BIN" -u "$USER" -h \
        -o '%i %j %b %T %M' 2>/dev/null | grep -i 'fpga' || true)"
fi
if [ -n "$held" ]; then
    echo
    echo "note: you already hold a job requesting an FPGA. If your cluster limits"
    echo "      FPGAs per user, the on-card job will queue until that job ends."
    printf '        %s\n' "$held"
fi

# The complete build chain, frozen into the submission snapshot so a run is
# reproducible from its own record. hw_f150.cfg calls four Tcl hooks:
# apply_iter69_kernel_clock_f150 (sources apply_f150_physical_islands),
# apply_iter75d_control_fanout (sources apply_iter66e_unpair, which sources
# apply_iter54_dma_timing -> apply_iter35_dma_w15_fifoaddr_fanout ->
# apply_iter23_dma_fanout), check_f150_physical_islands, and finish_f150_timing
# (sources check_iter75d_final_timing -> report_final_qor).
snapshot_files=(
    Makefile gdn_model.cpp gdn_model.h host.cpp hls_gdn_forward.tcl
    apply_iter66e_unpair.tcl apply_f150_physical_islands.tcl
    apply_iter54_dma_timing.tcl apply_iter35_dma_w15_fifoaddr_fanout.tcl
    apply_iter23_dma_fanout.tcl check_f150_physical_islands.tcl
    report_final_qor.tcl check_native_bf16_xo.py reconcile_exact_clock.py
    hw_f150.cfg apply_iter69_kernel_clock_f150.tcl
    apply_iter75d_control_fanout.tcl check_iter75d_final_timing.tcl
    finish_f150_timing.tcl run_hw_sbatch.sh slurm/hw_build.slurm slurm/hw_oncard.slurm
)
if [ -n "${REUSE_XO:-}" ]; then
    test -s "$REUSE_XO" && test -d "${REUSE_XO_REFERENCE:-}" || {
        echo "FATAL: REUSE_XO requires an existing XO and REUSE_XO_REFERENCE" >&2
        exit 2
    }
    snapshot_files+=(prepare_reused_xo.py)
fi
if [ "${STATE_ADDRESS_GATE:-0}" = 1 ]; then
    snapshot_files+=(gdn_eval.cpp all_bf16_layout_test.cpp check_state_writer_addresses.py)
fi
# A variant build (HW_CFG_TEMPLATE=... and/or extra hook Tcl) must freeze its
# extra inputs too: EXTRA_SNAPSHOT_FILES="fileA fileB" appends to the list.
if [ -n "${EXTRA_SNAPSHOT_FILES:-}" ]; then
    for extra in ${EXTRA_SNAPSHOT_FILES}; do
        snapshot_files+=("${extra}")
    done
fi
snapshot_files+=("${HW_CFG_TEMPLATE}")
echo "cfg tmpl   : ${HW_CFG_TEMPLATE}"
for snapshot_file in "${snapshot_files[@]}"; do
    test -s "${snapshot_file}" || {
        echo "FATAL: source/config file missing: ${snapshot_file}" >&2
        exit 2
    }
done
SNAPSHOT_PATH="${C_IMPL}/${DIAG}/source_snapshot.tar"
tar -cf "${SNAPSHOT_PATH}" "${snapshot_files[@]}"
sha256sum "${snapshot_files[@]}" > "${DIAG}/source_hashes.txt"
sha256sum "${SNAPSHOT_PATH}" > "${DIAG}/source_snapshot.sha256"
# Freeze job scripts as well: sbatch captures each script when submitted.
cp slurm/hw_build.slurm slurm/hw_oncard.slurm "$DIAG/"
cp ../scripts/check_gdn_c_parity.py "$DIAG/check_gdn_c_parity.py"
sha256sum "$DIAG/check_gdn_c_parity.py" >> "$DIAG/source_hashes.txt"
export SNAPSHOT_PATH

build_placement_args=()
if [ -n "${BUILD_PARTITION}" ]; then
    build_placement_args+=(--partition="${BUILD_PARTITION}")
fi
if [ -n "${BUILD_CONSTRAINT}" ]; then
    build_placement_args+=(--constraint="${BUILD_CONSTRAINT}")
fi
if [ -n "${BUILD_EXCLUDE}" ]; then
    build_placement_args+=(--exclude="${BUILD_EXCLUDE}")
fi
if [ -n "${BUILD_NODE}" ]; then
    build_placement_args+=(--nodelist="${BUILD_NODE}")
fi
if [ -n "${BUILD_EXCLUSIVE}" ]; then
    build_placement_args+=(--exclusive="${BUILD_EXCLUSIVE}")
fi
oncard_placement_args=()
if [ -n "${ONCARD_PARTITION}" ]; then
    oncard_placement_args+=(--partition="${ONCARD_PARTITION}")
fi
if [ -n "${ONCARD_EXCLUDE}" ]; then
    oncard_placement_args+=(--exclude="${ONCARD_EXCLUDE}")
fi
if [ -n "${ONCARD_NODE}" ]; then
    oncard_placement_args+=(--nodelist="${ONCARD_NODE}")
fi

build_id="$("$SBATCH_BIN" --parsable \
    --job-name="${TAG}_build" \
    --chdir="$C_IMPL" \
    "${build_placement_args[@]}" \
    --cpus-per-task="$BUILD_CPUS" \
    --mem="$BUILD_MEM" \
    --time="$BUILD_TIME" \
    --output="${C_IMPL}/${DIAG}/build.slurm-%j.log" \
    --export=ALL,TAG="$TAG",JOBS="$JOBS",BUILD_MIN_CPUS="$BUILD_CPUS",HLS_FREQ="$HLS_FREQ",LINK_FREQ="$LINK_FREQ",SUBMIT_C_IMPL="$C_IMPL",SNAPSHOT_PATH="$SNAPSHOT_PATH" \
    "$DIAG/hw_build.slurm")"
printf '%s\n' "$build_id" > "$DIAG/build.job_id"
echo
echo "build  job ${build_id}  -> ${DIAG}/build.slurm-${build_id}.log"
echo "detail log              -> ${DIAG}/build.live.log"

if [ "${SKIP_ONCARD:-0}" = "1" ]; then
    echo "on-card    : skipped (SKIP_ONCARD=1)"
else
    oncard_id="$("$SBATCH_BIN" --parsable \
        --job-name="${TAG}_oncard" \
        --chdir="$C_IMPL" \
        "${oncard_placement_args[@]}" \
        --time="$ONCARD_TIME" \
        --dependency="afterok:${build_id}" \
        --kill-on-invalid-dep=yes \
        --output="${C_IMPL}/${DIAG}/oncard.slurm-%j.log" \
        --export=ALL,TAG="$TAG",JOBS="$JOBS",HLS_FREQ="$HLS_FREQ",LINK_FREQ="$LINK_FREQ" \
        "$DIAG/hw_oncard.slurm")"
    printf '%s\n' "$oncard_id" > "$DIAG/oncard.job_id"
    echo "oncard job ${oncard_id}  -> ${DIAG}/oncard.slurm-${oncard_id}.log   (afterok:${build_id})"
fi

echo
echo "watch  : tail -F ${C_IMPL}/${DIAG}/build.live.log"
echo "queue  : squeue -u ${USER}"
