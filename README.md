# ππ SINN ensemble mesh

Interpolation-ready ππ scattering observables from the SINN production ensemble
(`final_v7`, `total_loss_max ≤ 4.0`, then the 10,000 lowest-loss survivors).

**10,000 replicas** on a fixed mesh: **280–1500 MeV**, **0.5 MeV** steps (2441 points).
Every array in a file shares the same `energy_mev` grid.

## Get the repo

Clone with Git — **do not download a ZIP** from GitHub. The dataset is stored with
Git LFS; a ZIP download only includes pointer files, not the actual NPZ data.

```bash
git clone https://github.com/smithwya/pipi_SINN_26.git
cd pipi_SINN_26
```

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+. NumPy is required; Matplotlib and Jupyter are only for the example notebook.

## Git LFS

Replica and summary `.npz` files are stored with [Git LFS](https://git-lfs.com/)
(~2.7 GB total). After cloning:

```bash
git lfs install   # once per machine
git lfs pull      # if files weren't fetched automatically
```

Without LFS (or if you downloaded a ZIP instead of cloning) you will get small
pointer files instead of real NPZ data. Check with
`file final_v7-lt4p0/ensemble_median.npz` — it should report data, not ASCII text.

## Layout

```
final_v7-lt4p0/
  ensemble_median.npz   # median over replicas
  ensemble_ci68.npz     # 16th / 84th percentile bands
  ensemble_ci95.npz     # 2.5th / 97.5th percentile bands
  replicas/             # model_seed_<seed>.npz
  metadata.json         # grid, units, schema
  manifest.csv          # checkpoint provenance
load_mesh.py            # loader + interpolation helpers
SINN_examples.ipynb
```

## Interpolate ensemble summaries

```python
from load_mesh import load_summary, interp_observable, interp_band
import numpy as np

median = load_summary("median")
ci95 = load_summary("ci95")

query = np.array([400.0, 600.0, 800.0])
s0 = interp_observable(median, "S0_phase_deg", query)
lower, upper = interp_band(ci95, "S0_phase_deg", query)
```

Or plain NumPy:

```python
import numpy as np

with np.load("final_v7-lt4p0/ensemble_median.npz") as d:
    s0_at_800 = np.interp(800.0, d["energy_mev"], d["S0_phase_deg"])
```

## Observables

- **Phase shifts (deg):** `S0`, `P1`, `S2`, `D0`, `D2`, `F1`, `G2` → `*_phase_deg`
- **Inelasticities:** `S0`, `P1`, `S2`, `D0`, `F1` → `*_inelasticity`
- **Partial waves:** `S0`, `P1`, `S2` → `*_partial_wave_re`, `*_partial_wave_im`

CI files store `<observable>_lower` and `<observable>_upper`.

## One replica

```python
from load_mesh import load_replica, interp_observable

replica = load_replica(1000066975)
s0 = interp_observable(replica, "S0_phase_deg", 800.0)
```

## Replica matrices (correlations)

```python
from load_mesh import load_summary, load_replica_matrices
import numpy as np

median = load_summary("median")
matrices, seeds = load_replica_matrices(["S0_phase_deg", "S0_inelasticity"])

e800 = int(np.argmin(np.abs(median["energy_mev"] - 800.0)))
np.corrcoef(matrices["S0_phase_deg"][:, e800], matrices["S0_inelasticity"][:, e800])
```

`load_replica_matrix(observable)` loads one observable into a `(n_replicas, n_energies)` array.
Pass `seeds=[...]` for a subset, or `query_energy_mev=...` to interpolate onto a custom grid.
Use `load_replica_matrices([...])` when you need several observables — each replica NPZ is read once.

## Partial waves

Ensemble Re/Im are already in the summary files. Use `interp_observable` and `interp_band`
on `*_partial_wave_re/im` like any other observable.

To compute amplitudes from replica phase shifts and inelasticities:

```text
t_l = [η_l exp(2i δ_l) − 1] / [2i √(1 − 4m_π²/s)]
```

```python
from load_mesh import load_metadata, partial_wave_amplitude

meta = load_metadata()
t = partial_wave_amplitude(
    replica["energy_mev"],
    replica["S0_phase_deg"],
    replica["S0_inelasticity"],
    m_pi_gev=meta["m_pi_gev"],
)
re, im = t.real, t.imag
```

See `metadata.json` for units and conventions.

## Notebook

`SINN_examples.ipynb` — interpolation, ensemble bands, replica matrices, and partial-wave plots.
