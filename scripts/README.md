# Scripts

Run them from the repository root. An arrow (→) means "calls".

## Make the inputs

| Script | Purpose |
|---|---|
| `create_gateddeltanet_env.sh` | Creates the Python environment (conda) for everything below |
| `convert_gdn_checkpoint_bf16.py` | Casts the checkpoint to BF16 |
| `export_gdn_c.py` | Writes the weight blob (`weights`); also the decode and WikiText fixtures (`decode`, `rolling`) |
| `export_all_bf16_reference.slurm` → `export_gdn_state.py` | GPU prefill: the decode state, the golden trajectory and the reference logits |
| `compare_gdn_c.py` | GPU golden for the decode fixture (used by `export_gdn_state.py`) |
| `gdn_native_bf16_product.py` | Emulates the FPGA's BF16 product on the GPU |

## Check correctness

| Script | Purpose |
|---|---|
| `decode_correctness_check.sh` | Builds the native model and checks its decode against the GPU golden |
| `check_gdn_c_parity.py` | Compares a native or hardware decode result with the golden |

## Model quality

| Script | Purpose |
|---|---|
| `slurm_fpga_eval_full.sh` | FPGA arm → `run_fpga_table3_eval.sh`, `run_fpga_table2_eval.sh`, `run_gdn_longbench_eval.py` |
| `fpga_lm_eval.py`, `fpga_eval_client.py` | LM Evaluation Harness backend: GPU prefill, FPGA scoring through a file queue |
| `run_gdn_precision_eval_arm.sh` | GPU arm (set `DTYPE`) → `run_gdn_table3_eval.sh`, `run_gdn_table2_eval.sh`, `run_gdn_longbench_eval.py` |
| `fla_lm_eval.py` | LM Evaluation Harness entry point for the GPU arms |
| `run_gdn_native_bf16_product_eval.slurm` | Matched-BF16 GPU arm → `test_gdn_native_bf16_product.py`, `gdn_bf16_state_patch.sh`, `verify_bf16_state_patch.py`, `verify_gdn_native_bf16_product_model.py`, then `run_gdn_precision_eval_arm.sh` |
| `eval_tasks/gdn_ruler_table2/`, `eval_configs/longbench_v1_table5.json` | RULER S-NIAH task definitions and the LongBench configuration |
| `test_fpga_eval_client.py` | Unit tests of the FPGA evaluation queue |

## Latency and power

| Script | Purpose |
|---|---|
| `slurm_fpga_tpot_power.sh` | FPGA and GPU in one job → `prepare_steady_decode_fixture.py`, `export_fpga_handoff_state.py`, `sample_device_power.py`, `benchmark_gpu_fp32.py`, `aggregate_power_eval.py` |
| `slurm_gpu_power_eval.sh` → `run_gpu_power_eval.py` | GPU arm on its own, on any NVIDIA GPU (`gpu_power.py`, `requirements_gpu_eval.txt`) |
| `aggregate_power_eval.py` | Combines timing and power traces into `comparison.json` and `comparison.csv` |
| `test_gpu_power_eval.py` | Unit tests of the energy accounting (CPU only) |

See [../docs/evaluation.md](../docs/evaluation.md) for the protocols.
