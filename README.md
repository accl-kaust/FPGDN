# FPGDN: GatedDeltaNet FPGA Accelerator

FPGDN is the code for the DATE 2027 paper
*Streaming FPGA Accelerator for Linear Attention Gated Delta Network Decoding*
(Zhiyan Yao and Suhaib A. Fahmy, KAUST).

It decodes the GatedDeltaNet-1.3B language model
([`m-a-p/1.3B-100B-GatedDeltaNet-pure`](https://huggingface.co/m-a-p/1.3B-100B-GatedDeltaNet-pure)),
a [Gated DeltaNet](https://openreview.net/forum?id=r8H7xhYPwz) model (Yang,
Kautz and Hatamizadeh, ICLR 2025), on an AMD Alveo U55C. One Vitis HLS kernel
runs all 24 layers, the final
normalization and the LM head for one token per call, at 150 MHz. The kernel
streams every dense weight once per token from all 32 HBM channels and keeps
the fixed-size recurrent state in HBM. A GPU prefills the prompt and hands the
state to the FPGA, which then decodes.

## Performance

Measured in the DATE 2027 paper: batch-one decode on the U55C and on an NVIDIA
A100 80GB PCIe in the same server. The GPU runs eager PyTorch with
`flash-linear-attention`.

| | U55C (this design) | A100 FP32 | A100 BF16 |
|---|---:|---:|---:|
| Time per output token | **16.25 ms** | 34.98 ms | 36.04 ms |
| Board power | 48.0 W | 91.5 W | 82.8 W |
| Energy per token | **0.779 J** | 3.215 J | 2.990 J |
| Speed-up of the U55C | — | 2.15x | 2.22x |
| Energy efficiency of the U55C | — | 4.13x | 3.84x |

Kernel execution takes 16.13 ms of the 16.25 ms (2.419 M cycles at 150 MHz).

| Model quality | WikiText ppl | Mean zero-shot accuracy (8 tasks) |
|---|---:|---:|
| GPU, FP32 | 16.8238 | 58.09 % |
| GPU, arithmetic-matched BF16 | 16.8270 | 58.13 % |
| U55C (this design) | 16.8271 | 58.15 % |

Device use, with the shell: 52 % of the LUTs, 32 % of the flip-flops, 61 % of
the DSPs, 68 % of the BRAM and 12 % of the URAM.

## Repository layout

| Path | Contents |
|---|---|
| `c_impl/gdn_model.cpp`, `gdn_model.h` | The HLS kernel (`gdn_forward`) and the shared C++ model |
| `c_impl/gdn_eval.cpp` | Native (CPU) decode driver: the bit-exact C model of the kernel |
| `c_impl/host.cpp` | XRT host program for the U55C |
| `c_impl/Makefile`, `run_hw_sbatch.sh`, `slurm/` | Build and on-card flow |
| `c_impl/hw_f150.cfg`, `c_impl/*.tcl` | The 150 MHz link recipe: HBM map and physical design |
| `c_impl/check_*.py`, `reconcile_exact_clock.py` | Gates that the build runs before and after the link |
| `c_impl/fixtures_*`, `c_impl/results_decode_golden/` | Test inputs and the GPU golden trajectory |
| `scripts/` | Input export, correctness checks, and the quality, latency and power evaluation |
| `docs/` | Architecture, hardware flow and evaluation guides |

## Requirements

- An AMD Alveo U55C with the platform `xilinx_u55c_gen3x16_xdma_3_202210_1` and
  XRT (the paper used XRT 2.13.479).
- Vitis 2024.2 installed under `/tools/Xilinx`. The native build also uses the
  Vitis HLS 2022.1 headers if they are present.
- A Slurm cluster for the one-command hardware flow. The build job needs about
  70 GB of memory and 60 GiB free in the node's `/tmp`, and it runs for 12 to
  14 hours.
- An NVIDIA GPU and a Python 3.11 environment to make the inputs and run the GPU
  references (the paper used an A100). `scripts/create_gateddeltanet_env.sh`
  creates it with conda. LongBench also needs `rouge` and `fuzzywuzzy`.

## Prepare the inputs

The large inputs are not in Git. Make them once, from the repository root.

1. Download the checkpoint at the revision the paper used:

   ```bash
   huggingface-cli download m-a-p/1.3B-100B-GatedDeltaNet-pure \
       --revision 930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa --local-dir checkpoints/gdn-1.3b
   ```

2. Cast it to BF16 (the GPU reference reads this copy):

   ```bash
   python scripts/convert_gdn_checkpoint_bf16.py checkpoints/gdn-1.3b checkpoints/gdn-1.3b-bf16
   ```

3. Export the weight blob for the kernel (5.87 GB):

   ```bash
   python scripts/export_gdn_c.py weights --model-name checkpoints/gdn-1.3b
   # -> c_impl/artifacts/gdn-1.3b-bf16w.gdnw
   ```

4. On a GPU node, export the decode state and the GPU reference logits:

   ```bash
   MODEL_DIR=checkpoints/gdn-1.3b-bf16 sbatch scripts/export_all_bf16_reference.slurm
   # -> c_impl/fixtures_decode/decode_ex0_native_bf16_product.gdnstate
   #    c_impl/artifacts/decode_native_bf16_product_64.gdnlog
   ```

To check your exports:

- The weight blob must have the SHA-256
  `ba81d3536e868e1057b81cc71354060cfba968c1b356b2fa70add3b83a84c298`.
- Step 4 rewrites the committed golden trajectory
  `c_impl/results_decode_golden/decode_native_bf16_product.decode.json`;
  `git status` must show no change.
- The state and logit files differ slightly every time you export them, even
  on the same GPU, because the GPU kernels are not deterministic (two exports
  on one A100 differ by a logit NRMSE of about 0.005). This is expected, and
  the hardware gates allow for it.

## Check the C model (no FPGA needed)

```bash
make -C c_impl
bash scripts/decode_correctness_check.sh --fast
```

The native model decodes from the GPU state. Its token trajectory must match
the GPU golden exactly, and every logit must match an independent CPU
computation. `--fast` runs 6 steps; omit it for the full check.

## Build and run on the U55C

```bash
make -C c_impl run_hw
```

On a host with the Slurm client, this submits two chained jobs:

1. **Build job.** It runs the native gate, HLS synthesis at 150 MHz with its
   architecture and timing gate, and a gate on the synthesized state-write
   addresses. Then it runs the Vivado link with the recipe in
   `c_impl/hw_f150.cfg`, which fails unless every clock closes at the requested
   period, and builds the host program.
2. **Card job** (starts only if the build succeeds). It decodes 8 and 64 tokens
   on the U55C. The trajectories must match the GPU golden exactly, and the
   logits must pass the GPU-logit gate.

Each run writes its logs, reports, image and on-card results to
`c_impl/diagnostics/<tag>/`.

We checked this flow from a fresh copy of this repository. The rebuilt
bitstream is byte for byte the paper's image, apart from the build date in its
header. It passes the 8- and 64-token card gates and decodes at 16.17 ms per
token (16.11 ms in the kernel) on the card the paper used. Placement settings such as `BUILD_NODE`,
`BUILD_EXCLUDE`, `BUILD_PARTITION` and `ONCARD_EXCLUDE` adapt the jobs to your
cluster; see [docs/hardware_flow.md](docs/hardware_flow.md) for every setting
and for a run without Slurm.

## Reproduce the paper's measurements

See [docs/evaluation.md](docs/evaluation.md). In short:

| Measurement | Command (from the repository root) |
|---|---|
| FPGA quality (WikiText and zero-shot) | `EVAL_TABLE=3 XCLBIN=<image> MODEL_DIR=<checkpoint> sbatch scripts/slurm_fpga_eval_full.sh` |
| GPU FP32 quality reference | `MODEL_ID=<checkpoint> DTYPE=float32 OUT_ROOT=<dir> scripts/run_gdn_precision_eval_arm.sh` |
| GPU matched-BF16 quality reference | `CHECKPOINT=<BF16 checkpoint> sbatch scripts/run_gdn_native_bf16_product_eval.slurm` |
| Latency and power, FPGA and GPU | `XCLBIN=<image> MODEL_DIR=<checkpoint> sbatch scripts/slurm_fpga_tpot_power.sh` |

## Documentation

- [docs/architecture.md](docs/architecture.md): the design and where each part is in the code.
- [docs/hardware_flow.md](docs/hardware_flow.md): the build and on-card flow, its settings, gates and outputs.
- [docs/evaluation.md](docs/evaluation.md): the quality, latency and energy protocols.

## Citation

If you use this accelerator, please cite:

```bibtex
@inproceedings{yao2027streaming,
  title     = {Streaming {FPGA} Accelerator for Linear Attention Gated Delta Network Decoding},
  author    = {Zhiyan Yao and Suhaib A. Fahmy},
  booktitle = {Design, Automation and Test in Europe Conference (DATE)},
  year      = {2027},
  note      = {To appear}
}
```

## License

Copyright (c) 2026 Zhiyan Yao, Suhaib A. Fahmy and King Abdullah University of
Science and Technology (KAUST). Released under the MIT License; see
[LICENSE](LICENSE).
