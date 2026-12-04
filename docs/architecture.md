# Architecture

This guide summarizes the design described in the paper and shows where each
part lives in the code. Section numbers and figures refer to the paper.

## Model and task

GatedDeltaNet-1.3B: 24 layers, hidden size 2048, 8 heads with key and value
dimension 256, a gated MLP of width 5632, 4-tap causal convolutions and a
vocabulary of 32000. The accelerator does batch-one **decode**: one call of the
kernel turns one input token into the next token.

The GPU prefills the prompt. Because GatedDeltaNet is a linear-attention model,
the result is a fixed-size state (the recurrent state of every head plus the
convolution history), not a growing KV cache. The host loads that state into
HBM once; the kernel then reads and updates it in place at every step.

## Data flow of one decode step

1. The host looks up the token's embedding and uploads it (8 KiB).
2. The kernel runs the 24 layers one after another. In each layer:
   - one joint QKVG projection, laid out head-major, so that each head is
     released as soon as its rows are ready;
   - a convolution actor that applies the 4-tap causal convolutions per head;
   - two recurrent islands that update the head's state and produce its
     output, while the GEMV engine already projects the next head;
   - output normalization and gating, the output projection, the residual;
   - the joint MLP gate/up projection, SwiGLU, the down projection.
3. The final normalization and the LM head produce FP32 logits; the kernel
   picks the next token (argmax) on chip.
4. The host reads back the token (64 bytes). The full logits stay in HBM and
   are read only when a test needs them.

Every dense projection runs on one shared GEMV engine: 97 calls per token,
including the LM head. Activations stay on chip; weights, the recurrent state
and the convolution history live in HBM.

## GEMV engine

- 32 independent 512-bit HBM readers, one per pseudo-channel, each with its own
  memory-to-stream (MM2S) reader and a small BRAM FIFO.
- 16 clusters, each with two multiply units on two channels. The activation
  vector moves from cluster to cluster through point-to-point streams instead
  of a device-wide broadcast.
- Each matrix is split by output rows over all 32 channels, so every weight is
  read exactly once per token: 1366528 beats of 64 bytes per channel, 2.799 GB
  of BF16 weights per token.
- Weights are stored as 8x32 tiles, so eight row contexts interleave and hide
  the 4-cycle latency of the FP32 accumulation.

## Arithmetic

| Value | Format |
|---|---|
| Weights, activations, convolution history, recurrent state | BF16 in memory |
| Products in the GEMV engine | BF16 x BF16, rounded to nearest-even BF16, then widened exactly to FP32 |
| Accumulation, normalization, residuals, convolution, state update | FP32 |
| Logits | FP32, with on-chip argmax |

The product rule is exactly: round to nearest-even first, then flush to zero
only if the rounded BF16 exponent is still zero. `gdn_native_bf16_mul_to_fp32()`
in `c_impl/gdn_model.cpp` is the reference implementation that the native C
model uses.

Two consequences matter when you test the design:

- The native C model reproduces the GPU golden trajectory exactly
  (`scripts/decode_correctness_check.sh`).
- The hardware does not match the native model bit for bit, and this is not a
  defect. IEEE 754 does not require `exp` and `log1p` to be correctly rounded,
  and the FPGA's floating-point cores and glibc differ in the last bit for some
  per-head decay values. So the on-card gate compares the hardware logits with
  the GPU reference using scale-aware metrics (NRMSE, cosine, top-5 overlap,
  argmax; see [hardware_flow.md](hardware_flow.md)), and the 8- and 64-token
  trajectories must still match exactly.

## Recurrent state

- 24 MiB in BF16, kept in HBM across tokens. It is striped over the tails of the
  weight shards on ports 28 to 31 (`GDN_RECURRENT_STATE_FIRST_PORT`,
  `GDN_RECURRENT_STATE_PORTS` in `gdn_model.h`).
- On each of these ports one reader streams a head's QKVG weights and then that
  head's state. A 4096-beat URAM FIFO per port buffers the state of all eight
  heads of a layer, so the weight stream never waits for the recurrence.
- Two recurrent islands work on disjoint value-column slices of the same head.
  Each head needs two passes over its state (a fused read/update formulation).

## HBM map

From `c_impl/hw_f150.cfg`:

| Kernel port | HBM bank | Holds |
|---|---|---|
| `weight_data_mm0` ... `weight_data_mm31` | `HBM[0]` ... `HBM[31]`, one bank each | the 32 weight shards; ports 28 to 31 also hold the recurrent state |
| `aux_weights` | `HBM[0]` (shared master with `weight_data_mm0`) | small per-layer FP32 weights (normalization scales, per-head scalars) |
| `workspace` | `HBM[0]` (same master) | the input embedding, scratch activations, the convolution history and the logits |

The U55C shell allows 32 masters, so `aux_weights` and `workspace` share the
master of port 0. The host takes every buffer's bank from the image, so the map
lives only in the link configuration.

## Code map

| Part | Where |
|---|---|
| Kernel top level | `gdn_forward()` in `c_impl/gdn_model.cpp` |
| GEMV engine | `gdn_gemv()` and the `gemv32_*` functions (readers, clusters, collectors, state writer) |
| Small projections (out dimension 8) | `gdn_gemv_tiny()` |
| Convolution | `gdn_depthwise_conv_silu_head_kind()` and the `gdn_*_qkvg_conv_*` functions |
| Recurrent islands | `gdn_recurrent_attention_island()`, `gdn_recurrent_attention_islands()`, `gdn_recurrent_merge_islands()` |
| Normalization, gating, MLP activation | `gdn_rmsnorm_rows_bf16()`, `gdn_output_norm_and_gate()`, `gdn_swiglu()` |
| Model constants and buffer layout | `c_impl/gdn_model.h` |
| Host-side preparation (shards, state, small weights) | `gdn_build_weight_shards()`, `gdn_scatter_recurrent_state()`, `gdn_pack_conv_tails_bf16()`, `gdn_build_aux_weights()` |
| Native decode driver | `c_impl/gdn_eval.cpp` |
| XRT host program | `c_impl/host.cpp` |
| HLS interface settings (shared by `vitis_hls` and `v++ -c`) | `c_impl/hls_gdn_forward.tcl` |

## Physical design (150 MHz link recipe)

`c_impl/hw_f150.cfg` sets the connectivity above, the Vivado directives
(`SSI_SpreadLogic_high` placement, `AggressiveExplore` physical optimization
before and after routing, `AlternateCLBRouting`) and four Tcl hooks:

| Step | Hook | What it does |
|---|---|---|
| Before `opt_design` | `apply_iter69_kernel_clock_f150.tcl` | Sets the kernel clock constraint to the requested period, then sources `apply_f150_physical_islands.tcl` (the floorplan of the compute islands) |
| Before `place_design` | `apply_iter75d_control_fanout.tcl` | Replicates eight high-fanout control drivers, then chains `apply_iter66e_unpair.tcl` (LUT un-pairing) and the DMA fanout repairs (`apply_iter54_*`, `apply_iter35_*`, `apply_iter23_*`) |
| After `place_design` | `check_f150_physical_islands.tcl` | Structural placement check |
| After post-route physical optimization | `finish_f150_timing.tcl` | Extra `Explore` and a focused kernel pass if setup still fails, then `check_iter75d_final_timing.tcl`: every clock must close at the requested period, and routing, DRC and bus skew must pass, or the link stops (`report_final_qor.tcl` saves the reports) |

The file names and the comments in the kernel and in this recipe still carry
the labels of the internal design iterations (for example `iter75d`). We kept
these files byte for byte as they were in the build that produced the paper's
image.
