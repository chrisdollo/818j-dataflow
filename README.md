# Does Structured Sparsity Reduce the Need for Dynamic Scheduling in Vision-Model Matrix Multiplication?

CMSC818J (Data-Specific Architectures), University of Maryland, Fall 2026.

Dynamic sparse accelerators such as SegFold use runtime scheduling to balance irregular work across PEs. This project measures, within one cycle-level simulator (SegFold) and on identical ResNet-50 layer matrices at matched density, how much that dynamic scheduling adds over a static execution order when the weight mask is **unstructured**, **N:M** or **tile-wise**. It also finds which SegFold runtime mechanism (k selection, mapping, folding) is responsible for the benefit.

- **Model:** ResNet-50 (post-ReLU activations), with a dense-activation control; DeiT-Tiny if time allows
- **Masks:** unstructured, N:M (2:4, 1:4) and tile-wise/TVW at matched 50% and 25% density (12.5% optional)
- **Simulator:** [SegFold-AE](https://github.com/PolyArch/SegFold-AE) (C++, cycle-level; Linux, ≥64 GB RAM)
- **Method:** a five-step SegFold variant ladder (full → in-order → window-1 → static → static-sorted), plus a row-permutation static variant and a structure-aware static/dynamic dispatcher

## Research questions

| | Question |
| --- | --- |
| RQ1 | At matched density, how do unstructured, N:M and tile-wise masks change effective-work imbalance (per row, per 16-row block, per tile) once activation sparsity is included? |
| RQ2 | How much does dynamic scheduling improve on a static order within SegFold, how does that change across masks and densities, and which mechanism accounts for it? |
| RQ3 | Does the benefit depend on matrix shape (especially K/M), layer type and activation density? |

## Repository layout

```
.
├── README.md
├── vision_sparse_accelerator_proposal_v3.txt   # full proposal (v3)
├── doc/
│   ├── tracker.tex                             # living project tracker (IEEE two-column)
│   ├── tracker.pdf                             # compiled tracker
│   ├── understanding.tex                       # plain-language explainer, built from the ground up
│   └── understanding.pdf                       # compiled explainer
├── deliverables/                               # earlier course submissions
├── papers/                                     # background papers
└── remote/                                     # SSHFS mount of the server folder (git-ignored)
    └── SegFold-AE/                             # simulator artifact; jobs/ holds sbatch scripts
```

## Server and cluster (UMIACS Nexus class account)

Simulations run on the UMIACS Nexus cluster under a class account. Official guide: [UMIACS wiki: ClassAccounts](https://wiki.umiacs.umd.edu/umiacs/index.php/ClassAccounts) (job details: [SLURM/JobSubmission](https://wiki.umiacs.umd.edu/umiacs/index.php/SLURM/JobSubmission)).

> **Data deadline:** Fall-semester class data may be archived and deleted as early as **January 1, 2027**. Copy anything you want to keep (results, configs, scripts) off the server before then.

### Logging in

1. Connect to the UMD GlobalProtect VPN if you are off campus.
2. SSH in with your UMD directory ID. `~/.ssh/config` has a `nexus` entry for `cdollo@nexusclass.umiacs.umd.edu` that keeps one connection open for 8 hours:

```bash
ssh -fN nexus          # log in once in the background (password + Duo push)
ssh nexus              # open a shell; no prompt while that connection is open
ssh -O check nexus     # check whether the connection is still open
ssh -O exit nexus      # close the connection
```

After a reboot or 8 hours idle, run `ssh -fN nexus` again.

You land on a **submission (login) node** (`nexusclass00`/`nexusclass01`: 2 cores, ~11 GB RAM). **Never run builds or simulations there**; heavy processes on submission nodes are killed. Run all compute through Slurm (below).

### Storage

| Path | What | Quota |
| --- | --- | --- |
| `/fs/classhomes/cdollo` | Home directory | 30 GB |
| `/fs/classhomes/cdollo/cmsc818J` | This project's server folder (mounted locally as `remote/`) | (part of home) |
| `/fs/class-projects/<semester><year>/<course>/<user>` | Extra project storage, requested by the TA/instructor | up to 100 GB |

### Mounting the server folder locally (`remote/`)

`remote/` is an SSHFS mount of `nexus:/fs/classhomes/cdollo/cmsc818J`, so server files can be opened in VS Code. It is in `.gitignore` (it is its own git repo). Requires `sshfs` and macFUSE (`brew install`; on first use, allow the macFUSE extension in System Settings → Privacy & Security).

```bash
# mount (VPN first if off campus; create the folder once with mkdir remote)
sshfs nexus:/fs/classhomes/cdollo/cmsc818J "$PWD/remote" \
  -o reconnect,ServerAliveInterval=15,ServerAliveCountMax=3,volname=cmsc818J

# unmount (close anything using the folder first)
cd ~ && umount "/Users/chrisdollo/Documents/Masters/UMD/818J Data Specific Architectures/Project/remote"
```

If the folder gives `Input/output error` (after sleep, a Wi-Fi change or a VPN drop), force-unmount with `umount -f <path>` and mount again. If `umount` says `Resource busy`, something still has the folder open. Use the mount for reading and editing files; run builds and simulations over `ssh nexus` and Slurm, not through the mount (much slower).

### Running jobs with Slurm

Class accounts may only use `--partition=class --account=class` with one of these QoS levels (per-job limits, checked with `show_qos`):

| QoS | CPUs | Memory | GPUs | Max walltime |
| --- | --- | --- | --- | --- |
| `default` | 4 | 32 GB | 1 | 3 days |
| `medium` | 8 | 64 GB | 2 | 2 days |
| `high` | 16 | 128 GB | 4 | 1 day |

Across all your running jobs the cap is 32 CPUs, 4 GPUs and 256 GB (`show_partition_qos`). The partition's default walltime is 60 minutes, so always pass `--time`. Compute nodes are `tron06`–`tron61` (48 cores; ~125 GB or ~250 GB RAM; see `show_nodes -p class`).

```bash
# interactive shell on a compute node (ends if your terminal closes)
srun -p class -A class --qos=default -c 4 --mem=8G -t 01:00:00 --pty bash

# one-off command on a compute node
srun -p class -A class --qos=high -c 16 --mem=32G -t 01:00:00 <command>

# batch job (keeps running after you log out); scripts live in SegFold-AE/jobs/
cd ~/cmsc818J/SegFold-AE && sbatch jobs/tab4_k_reordering.sbatch

squeue -u $USER                # list your jobs (PD = pending, R = running)
scancel <jobid>                # cancel one job
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS   # finished-job info
```

Batch scripts write their output to `SegFold-AE/logs/<jobname>_<jobid>.out`. Use `sbatch` for anything long; `srun` dies with your terminal.

### Software setup on the server

- **Python:** the system `python3` is 3.9, but the SegFold scripts need ≥ 3.10. Use the module and the project venv: `module load Python3/3.11.11 && source ~/cmsc818J/venv/bin/activate` (batch scripts use `#!/bin/bash -l` so `module` works). `module avail Python3` lists other versions.
- **SegFold build:** run on a compute node, not the login node:
  ```bash
  cd ~/cmsc818J/SegFold-AE
  srun -p class -A class --qos=high -c 16 --mem=32G -t 01:00:00 bash -c \
    "mkdir -p csegfold/build && cd csegfold/build && cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_RAMULATOR2=ON && make -j16"
  ```
  Ramulator2 is pinned to commit `be93be7` in `csegfold/CMakeLists.txt`; upstream `main` was restructured on 2026-06-27 and no longer compiles with SegFold.
- **Memory:** most SegFold experiments need ~4–5 GB per process; Fig. 11 breakdown needs ~50 GB and the Fig. 10 mapping ablation ~40 GB per process, so request `--qos=high --mem=128G` and run at most 2 of those in parallel.

## Project tracker

[doc/tracker.pdf](doc/tracker.pdf) is the living record of the project, written as a research paper. It has four sections: Motivation, Background, Setup and Design Choices, and Phases. It is updated after every step.

Rebuild it with:

```bash
cd doc && latexmk -pdf tracker.tex && latexmk -c
```

## Phases

| # | Phase | Status |
| --- | --- | --- |
| 1 | Build SegFold, reproduce a published result, run the ladder on one small matrix | Done (built on Nexus; Table IV reproduced exactly; 6-variant ladder passes on a synthetic matrix) |
| 2 | Extract ResNet-50 layers, generate masks, measure imbalance (RQ1) | Not started |
| 3 | Run the variant ladder on all layers and masks (RQ2, RQ3) | Not started |
| 4 | Dispatcher fitting and cross-validation; wide-K probe | Not started |
| 5 | Extensions (DeiT-Tiny, 12.5%, Spada) and write-up | Not started |
