# Dataflow Choice for Dual-Sparse LLMs: Prefill vs. Decode

CMSC818J (Data-Specific Architectures), University of Maryland, Fall 2026.

This project tests whether the best sparse-accelerator dataflow (inner product, outer product or Gustavson) for an LLM layer changes between **prefill** and **decode** when both weights and activations are sparse. It also finds the token count **N\*** where the winning dataflow flips.

- **Weight sparsity:** Wanda unstructured pruning at 30 / 50 / 70%
- **Activation sparsity:** TEAL-style per-layer magnitude thresholds at 30 / 50 / 70%
- **Models:** Llama-3.2-1B (primary), Qwen3-1.7B (if time allows)
- **Cost model:** analytical roofline model in Python/NumPy, Sparseloop-style, with hardware defaults taken from Flexagon

## Research questions

| | Question |
| --- | --- |
| RQ1 | How fast does skippable activation sparsity fall as N grows, compared with the independent-zeros prediction s^N? |
| RQ2 | Which dataflow wins at decode (N = 1) and at prefill (N = 64 to 1024), and does it beat dense and weight-sparse-only GEMM? |
| RQ3 | Where is N\*, and how does it move with sparsity levels, token tile size T and layer type? |

## Repository layout

```
.
├── README.md
├── CMSC818J Project Proposal ... .md   # full proposal
├── doc/
│   ├── tracker.tex                     # living project tracker (IEEE two-column)
│   └── tracker.pdf                     # compiled tracker
├── deliverables/                       # earlier course submissions
└── papers/                             # background papers
```

## Project tracker

[doc/tracker.pdf](doc/tracker.pdf) is the living record of the project, written as a research paper. It has four sections: Motivation, Background, Setup and Design Choices, and Phases. It is updated after every step.

Rebuild it with:

```bash
cd doc && latexmk -pdf tracker.tex && latexmk -c
```

## Phases

| # | Phase | Dates | Status |
| --- | --- | --- | --- |
| 1 | Setup and cost model skeleton | Nov 27 – Dec 1 | In progress |
| 2 | Sparsify and check accuracy | Dec 1 – 3 | Not started |
| 3 | Capture masks, measure the collapse (RQ1) | Dec 4 – 6 | Not started |
| 4 | Run the sweep (RQ2, RQ3) | Dec 7 – 9 | Not started |
| 5 | Sensitivity and second model | Dec 10 – 11 | Not started |
| 6 | Write-up | Dec 12 – 14 | Not started |
