# CMSC818J Project Proposal — Dataflow Choice for Dual-Sparse LLMs: Prefill vs Decode

Nov 26, 2026 · @Chris

This project tests whether the best sparse-accelerator dataflow for an LLM layer changes between prefill and decode when both weights and activations are sparse, and finds the token count where it flips.

## Motivation

LLM inference has two very different stages. **Prefill** processes the whole prompt at once (many tokens, compute-heavy). **Decode** generates one token at a time (one token, memory-bound: every weight is read for very little math).

Two kinds of sparsity can cut that cost:

- **Weight sparsity**: pruning (e.g. Wanda) zeroes 30 to 70% of the weights, fixed after pruning.
- **Activation sparsity**: training-free thresholding (e.g. TEAL) zeroes small activations at runtime, so the matching weights need not be read.

Sparse accelerators run sparse matrix multiply (SpGEMM) with one of several dataflows (inner product, outer product, Gustavson). Prior work (Flexagon, Spada, Misam) shows that no single dataflow wins on every input, so the choice must follow the workload.

The gap: dual-sparse LLM work so far looks at **decode only**. Celty (ICCAD '26) builds a fast dual-sparse GPU kernel, but at batch size 1, with one fixed dataflow and no prefill. Nobody has asked whether the right dataflow is the same for prefill and decode. Stage-separated LLM hardware is now being built (MICRO '26), so the answer directly tells designers what each stage's hardware should run.

## Building the logic from the ground up

The whole project follows from one observation: a weight row can be skipped only if its activation is zero for every token processed together.

1. **A layer is a matrix multiply.** Every linear layer computes Y = X · W. X holds the activations (N tokens × K features); W holds the weights (K × M).
2. **Decode means N = 1.** X is a single vector x. If x\_k = 0, the whole row k of W is never used, so it is never read. At 50% activation sparsity, half of W stays in memory. Decode is memory-bound, so this is a near-direct speedup. This is the effect Celty exploits.
3. **Prefill means N is large.** Row k of W can be skipped only if column k of X is zero for all N tokens processed together (call this the *all-zero rule*). If each activation were zero independently with probability s, that happens with probability s^N, which collapses fast (s = 0.5, N = 8 gives 0.4%). Real activations are correlated across tokens, so the true collapse is slower; measuring it is the first result. The N tokens are consecutive tokens of one prompt, as in prefill; the first token is reported separately because its unusually large activations could dominate the statistic.
4. **Weight sparsity survives.** Pruned weights stay zero for every token. So decode is sparse W × sparse x, while prefill drifts toward sparse W × mostly dense X. These are two different workloads.
5. **Dataflow = loop order, and each order skips different zeros.**
   - Inner product (IP): each output is a dot product of a row of X and a column of W. It must match nonzero indices on both sides; outputs are produced once, with no merging.
   - Outer product (OP): for each k, multiply column k of X by row k of W. It skips k under the all-zero rule from step 3, but makes many partial results that must be merged.
   - Gustavson (row-wise): for each token, scale the W rows picked by its nonzero activations and add them into that token's output row. It skips per token, but may re-read the same W row for many tokens.

   Each loop order also fixes how W sits in DRAM: IP reads W by columns (compressed by column), while OP and Gustavson read it by rows. This matters because DRAM is read in 32 to 64 B bursts. Skipping row k saves traffic only when W is stored by rows; under IP the zeros of x are spread across every column, so IP still reads almost all of W. The model uses Flexagon's formats for each dataflow, with one fixed operand orientation per dataflow, stated in the report.
6. **So the winner should move.** At N = 1, OP and Gustavson are nearly the same and skip the most weight traffic; given the storage point above, this decode result is mostly a check that the model behaves. The real question is prefill. As N grows, activation skipping fades and OP's merging cost grows, so IP, Gustavson, or even a plain dense GEMM may take over. The token count where this happens is the crossover N\*. An accelerator also does not have to process the whole prompt at once: working through it in token tiles of size T keeps more activation sparsity but reads W once per tile. T is therefore swept as its own axis, and N\* is reported in terms of it.
7. **Measure it with a roofline.** Each dataflow gets a cycle count = max(compute cycles, DRAM bytes ÷ bandwidth), the same roofline used in the 818J homework. A full FFN weight matrix (about 32 MB in FP16 for Llama-3.2-1B) never fits on-chip, so DRAM bytes depend on tiling. Each dataflow's loop nest and tile sizes are written down explicitly, and on-chip buffer size is swept, so that N\* reflects sparsity and not one arbitrary buffer choice. The winner is the dataflow with the fewest cycles; DRAM bytes are reported next to it.

$$
P(\text{row } k \text{ of } W \text{ skippable}) = s^{N} \quad \text{(independent zeros, activation sparsity } s\text{)}
$$

Example with ~50% activation sparsity in both cases (· = zero, ■ = nonzero, columns = features k1 to k6):

| | k1 | k2 | k3 | k4 | k5 | k6 |
| --- | --- | --- | --- | --- | --- | --- |
| Decode, token 1 | · | ■ | · | ■ | · | ■ |
| Prefill, token 1 | · | ■ | · | ■ | · | ■ |
| Prefill, token 2 | ■ | · | · | ■ | ■ | · |
| Prefill, token 3 | · | ■ | · | · | ■ | ■ |
| Prefill, token 4 | ■ | · | · | ■ | · | ■ |

In decode, rows k1, k3 and k5 of W are skipped. With 4 tokens, only k3 is zero for every token, so only one weight row is skipped.

## Research question

> With realistic weight sparsity (Wanda) and activation sparsity (TEAL-style thresholding) on current LLMs, which SpGEMM dataflow minimizes cycles (and DRAM traffic) in prefill versus decode, and at what token count N\* does the winner flip?

Sub-questions:

- **RQ1. Collapse.** How fast does skippable activation sparsity (rows of W skippable for all N tokens) fall as N grows, compared with the independent-zeros prediction s^N?
- **RQ2. Winner per stage.** Which of IP, OP and Gustavson has the fewest cycles and DRAM bytes at N = 1 (decode) and at prefill sizes (N = 64 to 1024), and does any of them beat a dense GEMM and a weight-sparse-only GEMM in prefill?
- **RQ3. Crossover.** Where is N\*, and how does it move with weight sparsity and activation sparsity (each 30/50/70%), token tile size T, and layer type (attention projections vs FFN)?

Hypotheses:

- H1: skippable activation sparsity falls well below the per-element level by N = 16, but slower than s^N because of correlation.
- H2: a different dataflow from the decode winner (OP/Gustavson) wins long prefill, and for long prompts it is close to the dense baseline.
- H3: N\* is small (tens of tokens), grows with activation sparsity, and grows with weight sparsity.

## Setup

The setup is two small current LLMs, real sparsity masks captured on Colab, and a transparent Python cost model for three dataflows plus two baselines; the only GPU step is capturing masks.

| Component | Choice | Why |
| --- | --- | --- |
| Models | Llama-3.2-1B, then Qwen3-1.7B if time allows | Current, widely used, SwiGLU/SiLU like larger LLMs; both fit on a Colab T4 (16 GB) or Mac MPS |
| Precision | FP32 on Colab T4, BF16 on Mac MPS | The T4 has no native BF16, and FP16 can overflow on these BF16-trained models; checked against dense perplexity first |
| Weight sparsity | Wanda, unstructured, 30 / 50 / 70% | Training-free, one pass, public code; same pruning Celty uses for its baselines |
| Activation sparsity | TEAL-style magnitude threshold per layer, 30 / 50 / 70% | Training-free, works on SiLU models; thresholds calibrated to hit each target level |
| Sparsity grid | Full 3 × 3 grid of weight × activation levels | Separates the effect of each kind of sparsity (needed for H3). Raw activations are captured once per pruned model and thresholded offline, so this costs no extra GPU time. The diagonal matches Celty's levels for comparison |
| Calibration data | C4, 128 samples | Standard Wanda calibration set |
| Evaluation + mask capture | WikiText-2 | Standard perplexity benchmark; its text gives the real activation masks |
| Layers | q, k, v, o, gate, up, down in early / middle / late blocks | Covers attention projections and FFN, the two shape families; attention score math (QKᵀ, softmax·V) is out of scope |
| Token counts N | 1, 2, 4, …, 1024 (powers of 2), consecutive tokens of one prompt | N = 1 is decode; 64 to 1024 covers typical prefill chunks |
| Token tile T | 1, 4, 16, 64, up to N | How many tokens the hardware processes together; trades kept activation sparsity against repeated W reads |
| Dataflows | Inner product, outer product, Gustavson | The three Flexagon supports; the standard SpGEMM design space |
| Baselines | Dense GEMM; weight-sparse-only GEMM (activations treated as dense) | Shows whether exploiting activation sparsity is still worth it in long prefill |
| Cost model | Own analytical model in Python/NumPy (Sparseloop-style) | Runs in seconds on CPU; every line understandable; inputs = real masks + a hardware config |
| Hardware config | PE count, on-chip buffer, DRAM bandwidth, FP16 + bitmap metadata | Defaults modelled on Flexagon's evaluated design; buffer size and bandwidth swept as sensitivity checks |
| Metrics | Skippable activation sparsity, effectual MACs, DRAM bytes (including the cost of compressing X at runtime), cycles (roofline), winner by cycles, N\*, perplexity | Answers RQ1 to RQ3, plus the accuracy cost of each sparsity level |

Scope note: results come from an analytical model, not a cycle-accurate simulator or a real chip. This is standard for dataflow studies (Sparseloop, Flexagon's early analysis) and is stated as a limitation. If time allows, 1 or 2 points are cross-checked against Sparseloop.

## Relevant background papers

Eight papers carry the question: three on dataflow choice, one on modelling, two on sparsity methods, two on LLM stages.

| Paper | Venue | What the project takes from it |
| --- | --- | --- |
| [Celty: SpMSpV GPU Kernel and SIMT Co-Design for Efficient Dual-Sparse LLM Inference](https://arxiv.org/abs/2608.01536) | ICCAD 2026 | Closest prior work: dual-sparse LLM decode at batch 1, one fixed dataflow, no prefill. Supplies the gap and the 30/50/70% levels |
| Flexagon | ASPLOS 2023 | The three dataflows (IP, OP, Gustavson) in one accelerator; defines the design space, the per-dataflow formats and the default hardware config |
| Spada | ASPLOS 2023 | Shows the best dataflow depends on the input, motivating per-stage choice |
| Misam | MICRO 2025 | Learned dataflow selection from sparsity features; shows sparsity pattern decides the winner |
| [Sparseloop](https://arxiv.org/abs/2205.05826) | MICRO 2022 | Template for analytical modelling of sparse accelerators (traffic, skipping, metadata) |
| [Wanda](https://arxiv.org/abs/2306.11695) | ICLR 2024 | Weight pruning method used |
| [TEAL: Training-Free Activation Sparsity in LLMs](https://arxiv.org/abs/2408.14690) | ICLR 2025 | Training-free activation sparsity for SiLU LLMs; thresholding method used |
| One Chiplet to Build Them All: Cost-Efficient Hardware Specialization for Stage-Separated LLM Inference (Zhu et al.) | MICRO 2026 | Stage-separated LLM hardware: why a per-stage dataflow answer matters |

The other papers from the literature review (Trapezoid, HiT, SegFold) are related work only; the project is deliberately not a SegFold extension.

## Phases and timeline

Six phases over about 2.5 weeks, assuming the final report is due around Dec 14 (shift the dates if the deadline differs). The cost model is the critical path and needs no GPU, so it is built first on synthetic masks, which also gives the s^N baseline for RQ1.

1. **Setup and cost model skeleton** (Nov 27 to Dec 1)
   - Request Llama-3.2-1B access on Hugging Face (gated); Colab / Mac environment: PyTorch, Transformers, datasets
   - IP, OP, Gustavson and the two baselines: loop nests, tile sizes, effectual MACs, DRAM bytes, cycles (roofline)
   - Sanity tests on tiny hand-checked matrices, dense inputs, and random masks (the independent-zeros case)
2. **Sparsify and check accuracy** (Dec 1 to 3)
   - Load Llama-3.2-1B; check dense WikiText-2 perplexity
   - Wanda pruning at 30 / 50 / 70% (C4 calibration)
   - Per-layer activation thresholds for 30 / 50 / 70%; perplexity table for the grid
3. **Capture masks and measure the collapse, RQ1** (Dec 4 to 6)
   - Hooks on q, k, v, o, gate, up, down; save weight masks and raw activations, threshold offline
   - Skippable activation sparsity vs N, against the s^N prediction
   - First figure: the collapse curve
4. **Run the sweep, RQ2 and RQ3** (Dec 7 to 9)
   - Layers × sparsity grid × N × T, Flexagon-style hardware config
   - Winner per (stage, layer, level); locate N\*
5. **Sensitivity and second model** (Dec 10 to 11)
   - Buffer size and bandwidth sweeps
   - Qwen3-1.7B through the same pipeline if time allows
6. **Write up** (Dec 12 to 14)
   - LaTeX report: intro, background, method, results, limitations
   - Slides for the class presentation
   - Clean the repo and notebook

## Expected deliverables

The headline result is one plot: the winning dataflow as a function of N, with N\* marked.

- **Code**: GitHub repo with the mask-capture notebook (Colab-ready) and the cost model, with tests
- **Mask dataset**: saved weight and activation masks per model, layer and sparsity level, so results can be re-run without a GPU
- **Figures**
  - Collapse curve: skippable activation sparsity vs N, measured against s^N (RQ1)
  - DRAM bytes and cycles vs N for IP, OP, Gustavson and the baselines, per layer type (RQ2)
  - Winner map over (N, sparsity level), N\* marked, and how N\* moves with tile size T (RQ3)
  - Roofline plot with decode and prefill points
- **Accuracy table**: perplexity over the weight × activation sparsity grid (plus dense) for each model run
- **Report**: LaTeX, about 6 pages in workshop-paper format, ready to extend into a paper (e.g. the SPICE workshop at MICRO)
- **Slides**: class presentation

Later extensions into research: a cycle-accurate check in Sparseloop or STONNE, larger models (8B), batched decode (N > 1 in decode), both operand orientations per dataflow, and a per-stage adaptive dataflow selector.
