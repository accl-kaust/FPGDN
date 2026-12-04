# Evaluation

The paper reports three things: model quality, decode latency and decode
energy. This guide gives the protocol and the commands for each. Run every
command from the repository root, in the Python environment from the README.
On a Slurm cluster, submit the `.slurm` and `slurm_*.sh` scripts with `sbatch`;
each one states its own resources in `#SBATCH` lines.

You need:

- `<checkpoint>`: a local copy of `m-a-p/1.3B-100B-GatedDeltaNet-pure` at
  revision `930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa` (README, step 1);
- `<BF16 checkpoint>`: its BF16 cast (README, step 2);
- `<image>`: the `gdn_forward.xclbin` that `make run_hw` built, under
  `c_impl/diagnostics/<tag>/artifacts/`;
- the weight blob `c_impl/artifacts/gdn-1.3b-bf16w.gdnw` (README, step 3).

## Model quality

The quality table compares the FPGA with two GPU references on the same samples:

| Arm | What it is | Command |
|---|---|---|
| FPGA | The GPU prefills each prompt; the U55C scores every continuation token with the kernel's own logits, one token per call | `EVAL_TABLE=3 XCLBIN=<image> MODEL_DIR=<checkpoint> sbatch scripts/slurm_fpga_eval_full.sh` |
| GPU, FP32 | The checkpoint in FP32: does the accelerator keep the model's quality? | `MODEL_ID=<checkpoint> DTYPE=float32 OUT_ROOT=results/gpu_fp32 scripts/run_gdn_precision_eval_arm.sh` |
| GPU, matched BF16 | The GPU reproduces the accelerator's arithmetic (BF16-rounded products, BF16 state): separates implementation effects from precision effects | `CHECKPOINT=<BF16 checkpoint> sbatch scripts/run_gdn_native_bf16_product_eval.slurm` |

- `EVAL_TABLE=3` is the paper's table: WikiText perplexity and zero-shot accuracy
  on LAMBADA, PIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, Social IQa
  and BoolQ, through the LM Evaluation Harness. `EVAL_TABLE=2` runs RULER
  S-NIAH and `EVAL_TABLE=5` runs LongBench; the paper mentions both without a
  table.
- The FPGA arm needs one GPU and one U55C in the same job. The host program
  serves scoring requests from a queue (`--eval-queue`), and the job builds it
  on the card node from this tree.
- The GPU arms run the same task sets (Tables 3, 2 and 5 in sequence). Always
  set `DTYPE` for the GPU launchers: `scripts/run_gdn_table3_eval.sh` alone
  defaults to `float16`, which is neither reference.
- The matched-BF16 job first checks the product rounding on the GPU, then
  temporarily patches the installed `fla` recurrent kernel to keep the state in
  BF16 (`scripts/gdn_bf16_state_patch.sh`), and restores it at exit. Do not use
  the same Python environment for other jobs while it runs.

Results land in `results/` (ignored by Git). The paper's table reports word
perplexity for WikiText, `acc_norm` for HellaSwag and ARC-Challenge, and `acc`
for the other tasks.

Quality is scored with teacher forcing, from each decoder's own log-likelihoods.
Free-running generation is not used, because any two independent
implementations of this model eventually choose a different token at some step
(here, the FPGA and the GPU first differ after several hundred tokens), and
after that point they decode different text.

## Latency and energy

### Workload

Both devices decode batch 1, one token per step, with teacher forcing:

- `scripts/prepare_steady_decode_fixture.py` takes a fixed 4096-token prompt and
  a fixed 4096-token teacher stream from `c_impl/fixtures_full/wikitext.gdnreq`
  and records their hashes;
- the GPU prefills the prompt once (`scripts/export_fpga_handoff_state.py`
  exports the state for the FPGA);
- both devices then consume the teacher stream in a loop, carrying the
  recurrent state across wraps.

Each device runs 60 s idle, 30 s warm-up and three 60 s measurement intervals.
Board power is sampled every second: the U55C's board sensor through `xbutil`,
and NVML on the GPU.

### Two time boundaries

| Boundary | U55C | GPU |
|---|---|---|
| Inner | `kernel_ms`: kernel start to completion | `device_time_ms`: CUDA events around the forward pass and argmax |
| Outer (TPOT) | `per_step_tpot_ms`: embedding lookup, 8 KiB upload, launch, kernel with on-chip argmax, 64-byte token read-back | `production_tpot_ms`: input preparation and transfer, dispatch, LM head, argmax, token return |

Compare the outer boundaries (TPOT) between devices; selecting the token is part
of producing it. Use the inner boundary only to attribute a change to the
kernel. Never compare one device's inner time with the other's outer time.

### Energy

Energy per token is the mean board power over the measurement intervals
divided by the throughput. Prefill and warm-up are outside the window. Report
gross joules per token, and next to it the idle-subtracted value together with
the idle power that you subtracted.

### Commands

FPGA and GPU in one job (the paper's protocol):

```bash
XCLBIN=<image> MODEL_DIR=<checkpoint> GPU_DTYPE=float32 PERF_ROOT=results/perf_fp32 \
    sbatch scripts/slurm_fpga_tpot_power.sh
XCLBIN=<image> MODEL_DIR=<checkpoint> GPU_DTYPE=bfloat16 PERF_ROOT=results/perf_bf16 \
    sbatch scripts/slurm_fpga_tpot_power.sh
```

Each run writes `comparison.json` and `comparison.csv` to its `PERF_ROOT`.

The GPU arm alone, on any NVIDIA GPU (no FPGA or XRT needed):

```bash
python -m pip install -r scripts/requirements_gpu_eval.txt
GPU_NAME=A100 sbatch scripts/slurm_gpu_power_eval.sh
```

To combine an FPGA run and a separate GPU run:

```bash
python scripts/aggregate_power_eval.py \
    --gpu-timing  <gpu>/gpu_timing.json   --gpu-power  <gpu>/gpu_power.jsonl \
    --fpga-timing <fpga>/fpga_timing.json --fpga-power <fpga>/fpga_power.jsonl \
    --output-json comparison.json --output-csv comparison.csv
```

The aggregator combines results; it does not check that the two runs used the
same fixture and boundaries. Check the recorded fixture hashes yourself.

## What the numbers do and do not claim

- The GPU baseline is eager PyTorch with `flash-linear-attention` at batch 1,
  the configuration a user gets by default. It is not a hand-optimized GPU
  implementation.
- Batch 1 is the target of the design, not a limit of the test harness. The
  claims are low per-token latency at batch 1, constant memory without a KV
  cache, and energy per token.
