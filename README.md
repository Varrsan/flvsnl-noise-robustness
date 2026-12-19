# Budget and Allocation: Why Adaptive and Uniform Label Smoothing Perform Alike under Label Noise

Code, experiment runners, analysis scripts, and the 605-run cache (`runs.json`) for reproducing the experiments, tables, and figures in the paper.

## Dependencies

- `torch`
- `torchvision`
- `numpy`
- `scipy`
- `matplotlib`

## Repository Contents

- `runs.json` — Cached results for all 605 training runs (including full configurations and per-epoch test, validation, and diagnostic trajectories).
- `flvsnl_core.py` — Core models, losses (static, adaptive, oracle, top-k, discard, and loss-side baselines), noise/validation split utilities, and caching logic.
- `flvsnl_sanity.py` — Pre-run assertions checking loss limits, gradient detachment/stop-gradient behavior, noise generation, and budget/ceiling constraints.
- `flvsnl_stage1b.py`, `flvsnl_stage1c.py`, `flvsnl_stage2.py`, `flvsnl_stage2b.py` — Experiment stage runners on KMNIST under symmetric label noise.
- `flvsnl_analyze.py`, `flvsnl_analyze1b.py`, `flvsnl_analyze1c.py`, `flvsnl_analyze2.py` — Stage-level analysis and summary scripts.
- `make_results_tables.py` — Generates LaTeX tables for the Results section from `runs.json`.
- `make_discussion_table.py` — Generates the LaTeX table for the Discussion section from `runs.json`.
- `make_appendix_tables.py` — Generates LaTeX tables for the Appendix from `runs.json`.
- `make_figures.py` — Generates vector PDF figures (`fig_protocol.pdf`, `fig_allocation.pdf`, `fig_noise.pdf`) from `runs.json`.
- `exploratory_notebook.ipynb` — Exploratory/interactive notebook used during development.

## Regenerating Paper Tables and Figures from `runs.json`

No GPU or retraining is required to regenerate the manuscript outputs from `runs.json`:

```bash
python3 make_results_tables.py   runs.json > results_tables.tex
python3 make_discussion_table.py runs.json > discussion_table.tex
python3 make_appendix_tables.py  runs.json > appendix_tables.tex
python3 make_figures.py          runs.json figs/
