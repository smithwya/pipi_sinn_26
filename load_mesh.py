"""Load ensemble mesh NPZ exports and interpolate 1D lineshapes.

This folder ships one fixed mesh per observable from 280 to 1500 MeV in
0.5 MeV steps. Every array in a replica or summary file shares the same
``energy_mev`` grid, so ``numpy.interp`` is all you need for lineshapes.

Repository layout::

    final_v7-lt4p0/
      ensemble_median.npz
      ensemble_ci68.npz
      ensemble_ci95.npz
      replicas/model_seed_<seed>.npz
      metadata.json
    load_mesh.py
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

DEFAULT_EXPORT_DIR = Path(__file__).resolve().parent / "final_v7-lt4p0"

SummaryKind = Literal["median", "ci68", "ci95"]

SUMMARY_FILES: dict[SummaryKind, str] = {
    "median": "ensemble_median.npz",
    "ci68": "ensemble_ci68.npz",
    "ci95": "ensemble_ci95.npz",
}

# Arrays that exist on every replica and on ensemble_median.npz.
OBSERVABLES = (
    "S0_phase_deg",
    "P1_phase_deg",
    "S2_phase_deg",
    "D0_phase_deg",
    "D2_phase_deg",
    "F1_phase_deg",
    "G2_phase_deg",
    "S0_inelasticity",
    "P1_inelasticity",
    "S2_inelasticity",
    "D0_inelasticity",
    "F1_inelasticity",
    "S0_partial_wave_re",
    "S0_partial_wave_im",
    "P1_partial_wave_re",
    "P1_partial_wave_im",
    "S2_partial_wave_re",
    "S2_partial_wave_im",
)


def resolve_export_dir(export_dir: str | Path | None = None) -> Path:
    """Return the mesh export directory, defaulting to ``final_v7-lt4p0``."""
    path = Path(export_dir) if export_dir is not None else DEFAULT_EXPORT_DIR
    if not path.is_dir():
        raise FileNotFoundError(f"mesh export directory not found: {path}")
    return path


def load_metadata(export_dir: str | Path | None = None) -> dict:
    """Read ``metadata.json`` for mesh bounds, units, and schema."""
    path = resolve_export_dir(export_dir) / "metadata.json"
    return json.loads(path.read_text())


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load every array from one NPZ file into a plain dict."""
    arrays: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            arrays[key] = np.asarray(archive[key])
    return arrays


def load_summary(
    kind: SummaryKind = "median",
    export_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load ``ensemble_median.npz``, ``ensemble_ci68.npz``, or ``ensemble_ci95.npz``."""
    root = resolve_export_dir(export_dir)
    return load_npz(root / SUMMARY_FILES[kind])


def load_replica(
    seed: int | str,
    export_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load one replica by seed, e.g. ``load_replica(100096522)``."""
    root = resolve_export_dir(export_dir)
    path = root / "replicas" / f"model_seed_{seed}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"replica not found: {path}")
    return load_npz(path)


def list_replica_seeds(export_dir: str | Path | None = None) -> list[int]:
    """Return sorted replica seeds present under ``replicas/``."""
    root = resolve_export_dir(export_dir) / "replicas"
    seeds: list[int] = []
    for path in root.glob("model_seed_*.npz"):
        seeds.append(int(path.stem.removeprefix("model_seed_")))
    return sorted(seeds)


def load_replica_matrix(
    observable: str,
    *,
    seeds: list[int] | None = None,
    query_energy_mev: np.ndarray | None = None,
    export_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack one observable from many replicas into a 2D array.

    Returns ``(values, seeds)`` where ``values`` has shape
    ``(n_replicas, n_energies)`` and row ``i`` corresponds to ``seeds[i]``.
    Pass ``query_energy_mev`` to interpolate every replica onto a custom grid.

    For several observables, prefer :func:`load_replica_matrices` so each replica
    NPZ is read once instead of once per observable.
    """
    matrices, seed_array = load_replica_matrices(
        [observable],
        seeds=seeds,
        query_energy_mev=query_energy_mev,
        export_dir=export_dir,
    )
    return matrices[observable], seed_array


def load_replica_matrices(
    observables: Sequence[str],
    *,
    seeds: list[int] | None = None,
    query_energy_mev: np.ndarray | None = None,
    export_dir: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Stack several observables from the same replicas in one disk pass.

    Returns ``(matrices, seeds)`` where each ``matrices[observable]`` has shape
    ``(n_replicas, n_energies)``. Each replica file is loaded once and every
    requested observable is interpolated from that file.
    """
    obs_list = list(observables)
    if not obs_list:
        raise ValueError("observables must contain at least one name")

    unknown = [obs for obs in obs_list if obs not in OBSERVABLES]
    if unknown:
        raise KeyError(f"unknown observables {unknown!r}; expected names from {OBSERVABLES}")

    root = resolve_export_dir(export_dir) / "replicas"
    seed_list = list(list_replica_seeds(export_dir)) if seeds is None else list(seeds)
    if not seed_list:
        raise FileNotFoundError(f"no replicas found under {root}")

    first = load_replica(seed_list[0], export_dir)
    mesh_energy = first["energy_mev"]
    target_energy = np.asarray(query_energy_mev, dtype=float) if query_energy_mev is not None else mesh_energy

    matrices = {
        observable: np.empty((len(seed_list), target_energy.size), dtype=float)
        for observable in obs_list
    }

    def fill_row(row: int, replica: dict[str, np.ndarray]) -> None:
        energy = replica["energy_mev"]
        for observable in obs_list:
            matrices[observable][row] = lineshape(energy, replica[observable], target_energy)

    fill_row(0, first)
    for row, seed in enumerate(seed_list[1:], start=1):
        fill_row(row, load_replica(seed, export_dir))

    return matrices, np.asarray(seed_list, dtype=int)


def lineshape(
    energy_mev: np.ndarray,
    values_on_mesh: np.ndarray,
    query_energy_mev: float | np.ndarray,
) -> np.ndarray:
    """Linearly interpolate one observable onto query energies (MeV)."""
    return np.interp(np.asarray(query_energy_mev, dtype=float), energy_mev, values_on_mesh)


def interp_observable(
    data: dict[str, np.ndarray],
    observable: str,
    query_energy_mev: float | np.ndarray,
) -> np.ndarray:
    """Interpolate a named observable using the file's ``energy_mev`` grid."""
    if observable not in data:
        raise KeyError(f"unknown observable {observable!r}; expected one of {sorted(data)}")
    return lineshape(data["energy_mev"], data[observable], query_energy_mev)


def interp_band(
    ci_data: dict[str, np.ndarray],
    observable: str,
    query_energy_mev: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate lower/upper CI arrays for one observable."""
    lower = lineshape(
        ci_data["energy_mev"],
        ci_data[f"{observable}_lower"],
        query_energy_mev,
    )
    upper = lineshape(
        ci_data["energy_mev"],
        ci_data[f"{observable}_upper"],
        query_energy_mev,
    )
    return lower, upper


def partial_wave_amplitude(
    energy_mev: np.ndarray,
    phase_deg: np.ndarray,
    inelasticity: np.ndarray,
    *,
    m_pi_gev: float | None = None,
) -> np.ndarray:
    """Compute the complex partial-wave amplitude from δ_l and η_l.

    Uses the mesh convention documented in ``metadata.json``:

    ``t_l = [η_l exp(2 i δ_l) − 1] / [2 i sqrt(1 − 4 m_π² / s)]``

    with ``sqrt(s) = energy_mev`` expressed in GeV. Inputs must broadcast;
    typical shapes are 1D mesh arrays of equal length.
    """
    if m_pi_gev is None:
        m_pi_gev = 0.13957

    energy = np.asarray(energy_mev, dtype=float)
    phase = np.asarray(phase_deg, dtype=float)
    eta = np.asarray(inelasticity, dtype=float)
    s = (energy / 1000.0) ** 2
    denominator = 2j * np.sqrt(1.0 - 4.0 * m_pi_gev**2 / s)
    return (eta * np.exp(2j * np.deg2rad(phase)) - 1.0) / denominator


if __name__ == "__main__":
    export = resolve_export_dir()
    meta = load_metadata(export)
    median = load_summary("median", export)

    print(f"export: {export}")
    print(f"mesh: {meta['energy_min_mev']}–{meta['energy_max_mev']} MeV, {meta['energy_points']} points")
    print(f"observables: {', '.join(OBSERVABLES[:4])}, ...")

    query = np.linspace(400.0, 900.0, 6)
    s0 = interp_observable(median, "S0_phase_deg", query)
    for energy, value in zip(query, s0):
        print(f"S0 phase at {energy:.1f} MeV: {value:.3f} deg")
