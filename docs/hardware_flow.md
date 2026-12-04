# Hardware flow

`make -C c_impl run_hw` builds the 150 MHz image from source and tests it on a
U55C. It needs the inputs from the README ("Prepare the inputs") and a Slurm
cluster. It returns at once; the work runs in two chained jobs.

## What the two jobs do

**Build job** (`c_impl/slurm/hw_build.slurm`). The submitter first freezes the
build inputs into `source_snapshot.tar`, so later edits cannot change a queued
build. The job unpacks the snapshot into the node's `/tmp` and runs these steps
in order. Each step must pass before the next one starts:

| Step (`build.phase`) | What it checks or makes |
|---|---|
| `preflight` | CPUs allocated, Vitis 2024.2 and the U55C platform present, at least 60 GiB free in `/tmp` |
| `native_gate` | Builds the native model and the BF16 layout test; decodes 6 and 32 tokens from the GPU state and requires the GPU golden trajectory exactly |
| `xo` | HLS synthesis of `gdn_forward` at 150 MHz (`v++ -c`) |
| `xo_gate` | `check_native_bf16_xo.py`: architecture, initiation intervals, timing and local resources against fixed bounds |
| `state_address_gate` | `check_state_writer_addresses.py`: the synthesized recurrent-state writers produce the right HBM addresses, before and after Vivado synthesis |
| `vivado_link` | `v++ -l` with `hw_f150.cfg` and its Tcl hooks, then the host program. The link stops unless every clock closes at the requested period and routing, DRC and bus skew pass |
| (after the link) | `reconcile_exact_clock.py` writes the requested 150 MHz into the image's clock metadata, only if the link's timing evidence proves closure (see below) |

**Card job** (`c_impl/slurm/hw_oncard.slurm`), which starts only if the build
succeeds. It finds the allocated U55C by its PCIe address and runs the host
program for 8 and then 64 decode steps. Each run must reproduce the GPU golden
trajectory exactly (`scripts/check_gdn_c_parity.py`) and pass the GPU-logit
gate in the host program, which compares the full logit vector with the GPU
reference at every step:

| Rule | Limit |
|---|---|
| Top-1 token | identical at every step |
| Top-5 tokens (in any order) | at least 4 of 5 agree at every step |
| Cosine similarity | at least 0.9995 at every step |
| NRMSE | at most 0.04 in the worst step, at most 0.01 over all steps |
| Largest difference | at most 0.5, and at most 10 % of the step's RMS |

The top-5 rule allows one swap because the GPU reference itself is not
deterministic: at a few steps the 5th and 6th tokens are within 0.03 of each
other, and two GPU exports can rank them differently. The card job uses the
host program, image and Makefile of its own build, never the working tree.

### Why the clock metadata is reconciled

Vitis decides automatic frequency scaling from a timing report that it writes
*before* the final Tcl hook closes the design. So an image that closes at
150 MHz can still say 149 MHz in its metadata, and XRT would then run the
kernel at 149 MHz. `reconcile_exact_clock.py` changes the metadata to the
requested frequency only when the hook's `exact_clock_gate.tsv` shows every
clock non-negative at that period. It never changes the bitstream, keeps the
original file as `gdn_forward.xclbin.vpl_metadata.bak`, and fails the build
otherwise. The image that the build copies back therefore says exactly
150 MHz, or the build fails.

## Settings

Set them in the environment of `make run_hw`, for example
`BUILD_NODE=node01 make -C c_impl run_hw`.

| Setting | Default | Meaning |
|---|---|---|
| `WEIGHTS` | `artifacts/gdn-1.3b-bf16w.gdnw` | Weight blob (paths are relative to `c_impl/`, or absolute) |
| `DECODE_FIXTURE` | `fixtures_decode/decode.gdnreq` | Decode request |
| `DECODE_STATE` | `fixtures_decode/decode_ex0_native_bf16_product.gdnstate` | GPU-exported state |
| `DECODE_GOLDEN` | `results_decode_golden/decode_native_bf16_product.decode.json` | GPU golden trajectory |
| `GPU_LOGITS_REFERENCE` | `artifacts/decode_native_bf16_product_64.gdnlog` | GPU reference logits for the card gate |
| `LOGITS_REFERENCE` | empty | Optional native logits, for debugging only (not a gate) |
| `HLS_FREQ`, `LINK_FREQ` | `150` | Clocks in MHz. `hw_f150.cfg` only supports 150 MHz |
| `JOBS` | `48` | Parallel jobs; also part of the build folder name |
| `VIVADO_SYNTH_JOBS`, `VIVADO_IMPL_JOBS` | `16`, `8` | Vivado parallelism |
| `BUILD_PARTITION`, `ONCARD_PARTITION` | the `#SBATCH` lines | Slurm partitions (`build` and `light` in the scripts) |
| `BUILD_NODE`, `BUILD_EXCLUDE`, `BUILD_CONSTRAINT` | empty | Slurm `--nodelist`, `--exclude`, `--constraint` for the build |
| `BUILD_EXCLUSIVE` | empty | `user` keeps other users' jobs off the build node (see below) |
| `BUILD_CPUS`, `BUILD_MEM`, `BUILD_TIME` | `48`, `192G`, `2-00:00:00` | Build job resources |
| `ONCARD_NODE`, `ONCARD_EXCLUDE` | empty | Slurm `--nodelist`, `--exclude` for the card job |
| `ONCARD_TIME` | `4:00:00` | Card job time limit |
| `SKIP_ONCARD` | `0` | `1` submits only the build |
| `SBATCH_BIN`, `SQUEUE_BIN` | from `PATH` | Slurm commands |

The card job asks Slurm for `--gres=fpga:u55c:1`. If your cluster names the
card differently, change that line in `c_impl/slurm/hw_oncard.slurm`.

## Outputs

Every submission writes to `c_impl/diagnostics/<tag>/` (the tag is
`hw_<date>_<time>_<pid>`; the submitter prints it and both job IDs):

| File or folder | Contents |
|---|---|
| `build.live.log`, `build.slurm-<job>.log` | Live tool output and the job log |
| `native_gate.live.log`, `xo_gate.log`, `state_address_gate.live.log` | Gate logs |
| `physical_finish.live.log`, `exact_clock.log` | Timing passes of the final hook; the clock-metadata verdict |
| `impl_1.runme.log`, `gdn_final_qor/`, `reports/` | Vivado implementation log and reports |
| `build.phase`, `build.exit`, `oncard.exit` | Phase and exit markers (`0` means success) |
| `source_snapshot.tar`, `source_hashes.txt` | The exact inputs of this build |
| `artifacts/<build folder>/` | `gdn_forward.xclbin`, `host.exe` and their SHA-256 manifests |
| `on_card/` | Results of the 8- and 64-step card runs, with timings |

## Run time and resources

On the build node of the paper (AMD EPYC 7763), a build took 12.4 hours (the
paper's image) and 13.7 hours (our check of this repository) from job start to
image. It needed up to 67 GiB of memory and wrote about 59 GiB to the node's
`/tmp`. Most of the time is the Vivado link. The card job takes about a minute.

## Things that affect a build

- **Toolchain on the build node.** The node needs Vitis 2024.2 under
  `/tools/Xilinx` and the U55C platform under `/opt/xilinx/platforms`. The
  preflight stops within seconds if either is missing.
- **Disk.** The link writes about 59 GiB to the node's `/tmp`; the preflight
  requires 60 GiB free at the start.
- **Timing margin.** The design closes 150 MHz with very little margin (the
  final hook ends at 0.000 ns). Identical inputs on the same build node gave the
  same implementation: our check of this repository rebuilt the paper's
  bitstream byte for byte, apart from the build date in its header. One earlier
  build that shared its node with other users' jobs placed differently and
  missed 150 MHz by 0.045 ns, so use `BUILD_EXCLUSIVE=user` when you can.
- **C++ runtime on the card node.** The card job runs the host program that the
  build job compiled. If the build node has a newer `libstdc++` than a card
  node, keep the card job off that node with `ONCARD_EXCLUDE`.

## Run without Slurm

The same steps by hand, in `c_impl/` on a machine with Vitis 2024.2, the
platform and a U55C:

```bash
make gdn_eval all_bf16_layout_test && ./all_bf16_layout_test
bash ../scripts/decode_correctness_check.sh --decode-len 32 --limit 1
make xo                                   # HLS synthesis, about 1 hour
python3 check_native_bf16_xo.py build.hw.gdn32.h150.f150.o48
make xclbin host                          # Vivado link, most of the build time
python3 reconcile_exact_clock.py build.hw.gdn32.h150.f150.o48/gdn_forward.xclbin \
    "$(find build.hw.gdn32.h150.f150.o48 -path '*/gdn_final_qor/exact_clock_gate.tsv' | head -1)" \
    150 reconcile_out
./host.exe build.hw.gdn32.h150.f150.o48/gdn_forward.xclbin artifacts/gdn-1.3b-bf16w.gdnw \
    fixtures_decode/decode.gdnreq oncard_64.json 0 --decode \
    --decode-from-state fixtures_decode/decode_ex0_native_bf16_product.gdnstate \
    --decode-len 64 --gpu-logits-reference artifacts/decode_native_bf16_product_64.gdnlog
python3 ../scripts/check_gdn_c_parity.py --decode \
    --golden results_decode_golden/decode_native_bf16_product.decode.json --c oncard_64.json
```

The device argument of `host.exe` (`0` above) is an XRT index or a PCIe address
such as `0000:41:00.1`. The address is safer when a node has several cards.
`make help` lists the targets and settings.

## HLS synthesis only

```bash
cd c_impl
vitis_hls -f test.tcl
```

This synthesizes `gdn_forward` for the U55C part with the same interface
settings that `v++ -c` uses (`hls_gdn_forward.tcl`).
