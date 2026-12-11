# Asymmetric Small-World Rewiring in Higher-Order Kuramoto Networks

Numerical and analytical investigation of how independent **pairwise small-world rewiring ($p_1$)** and **triadic small-world rewiring ($p_2$)** asymmetrically reshape the trade-off between **local linear stability ($-\lambda_2$)** and **global basin stability ($S_B$)** in 2-simplicial Kuramoto oscillator networks, anchored on Zhang et al., *Science Advances* **10**, eado8049 (2024).

**Manuscript:** `manuscript/main.tex` (REVTeX 4.2, `aps`, `pre`) compiles to `manuscript/main.pdf`; figures are pulled from `figures/` via `\graphicspath`.

## Repository Structure

```text
.
├── core_physics.py          # Vetted physics kernel (ring 2-simplex, rewiring, J spectrum, GPU RK4)
├── tests/
│   └── test_physics.py      # Physics invariants, Fourier spectrum, FD Jacobian & checkpoint tests
├── experiments/
│   ├── _common.py           # Atomic per-point checkpointing, SIGINT handler, ensemble & asym kernels
│   ├── exp0_validation.py   # Step 0: dt/T_max/FP32-vs-FP64 audit + Sci. Adv. 2024 ring baseline
│   ├── exp1_1d_slices.py    # Step 1: High-res 1D sweeps (p1 only, p2 only, p1=p2) across sigma_delta
│   ├── exp2_2d_phase.py     # Step 2: 2D (p1, p2) phase diagram (-lambda_2, S_B, twisted, clusters)
│   ├── exp3_robustness.py   # Step 3: Finite-size (N=167), r=3, & asymmetric sin(2*tj - tl - ti)
│   ├── exp4_degree_preserving.py # Step 4 (PRE): Maslov-Sneppen degree-preserving vs WS control
│   ├── exp5_highres_and_fss.py   # Step 5 (PRE): 12-worker CPU spectral atlas + N=41..251 FSS + 15x15 2D
│   ├── exp6_heterogeneous_freq.py# Step 6 (PRE): Quenched natural-frequency disorder / unpinning
│   └── exp7_referee_controls.py  # Step 7 (PRE): Spectrum-matched coupling, local-degree normalization,
│                                 #   degree-preserving sweep to N=503, node-level pinning statistics
├── plotting/
│   └── make_figures.py      # Publication-grade PDF + 300dpi PNG figures (fig1..fig8, colorblind-safe)
├── manuscript/
│   ├── main.tex             # Full PRE-style manuscript
│   ├── references.bib       # Bibliography
│   ├── main.pdf             # Compiled PDF
│   └── response_to_referee.md # Point-by-point response to referee reports
├── data/                    # Auto-created atomic checkpoint files (.npz + .csv)
└── figures/                 # Auto-created manuscript figures (.pdf + .png)
```

## Daytime-Only Compute & Atomic Checkpointing

All sweep scripts (`exp0`–`exp7`) save state atomically after **every single grid point** via temporary file write + `os.fsync` + `os.replace` into `data/<name>.npz` and `data/<name>.csv`, with deterministic `SeedSequence` per grid point:
- Press `Ctrl+C` once at any time to let the active GPU batch finish its current grid point, flush the checkpoint cleanly, and exit.
- Re-run the exact same command the next morning to resume seamlessly from the first unfinished point with bit-for-bit identical random seeds.
- Pass `--force-restart` to discard an existing checkpoint and recompute from scratch.

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run physics & numerical validation suite
pytest -v tests/test_physics.py

# 2. Run experimental campaign (resumable at any point)
python experiments/exp0_validation.py
python experiments/exp1_1d_slices.py
python experiments/exp2_2d_phase.py
python experiments/exp3_robustness.py
python experiments/exp4_degree_preserving.py
python experiments/exp5_highres_and_fss.py
python experiments/exp6_heterogeneous_freq.py
python experiments/exp7_referee_controls.py

# 3. Generate publication figures (PDF + 300dpi PNG)
python plotting/make_figures.py

# 4. Compile the manuscript (from manuscript/)
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Data

`data/` contains the raw checkpointed outputs of every experiment (`*.csv` for inspection, `*.npz` for the exact arrays used in the figures). `figures/` contains the manuscript figures as vector PDFs plus 300 dpi PNGs.

## Citation

If you use this code or data, please cite the accompanying manuscript (in preparation):

> Tianyu Wei, *Asymmetric Small-World Rewiring Reshapes the Linear-versus-Basin Stability Trade-off in Higher-Order Kuramoto Networks*, preprint (2026).

Author: Tianyu Wei (卫天宇), School of Physical Sciences, University of Science and Technology of China, Hefei, Anhui 230026, China.
