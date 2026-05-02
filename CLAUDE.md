# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Abaqus Python scripting project for finite element analysis of chiral honeycomb cellular structures. Generates random chiral unit cell geometries, runs explicit dynamics compression simulations, and computes effective mechanical properties (stiffness, Poisson's ratio). Primary use case: generating training datasets for neural network surrogate models.

## Code Architecture

All active code is in `src/` (Abaqus 2024 / Python 3.10):

- **`modeling.py`** — Geometry generation. `single_cell_generation(r, l)` creates one chiral unit cell (4 lines forming a diamond + 4 arcs connecting to cell boundaries). `assemble_cells()` grids cells across `x_number × y_number` positions, applies per-cell random radius/thickness, and returns aggregated geometry with per-cell boundary metadata.

- **`simulation_core.py`** — Abaqus FEA pipeline. `run_simulation()` handles the full workflow: model creation, material (E=80GPa, ν=0.4), per-cell shell sections via `getByBoundingBox`, explicit dynamics step with displacement load (U1=-10), frictionless self-contact, S4R/S3R shell meshing, job submission, and ODB post-processing (effective stiffness, Poisson's ratio, strain energy). Returns dict with `E_eff_GPa`, `poisson`, `mass`, `strain_energy`.

- **`dataset_worker.py`** — Single-sample worker launched by `run_dataset.py`. Reads JSON config → loads params from .npy → calls `run_simulation()` → saves result JSON. Abaqus entry point: `abaqus cae noGUI=dataset_worker.py -- <config.json>`.

- **`run_dataset.py`** — Dataset generation manager. Sobol low-discrepancy sampling of parameter space (tt ∈ {1,2}, rr ∈ [2,3]), parallel scheduling via ThreadPoolExecutor, checkpoint/resume, builds final `dataset.npz` + `dataset_summary.csv`.

- **`main_workflow.py`** — Standalone timing benchmark across grid sizes (7×7, 9×9, 11×11).

- **`generate_dxf.py`** — 2D DXF export using ezdxf.
- **`generate_stl.py`** — 3D printable STL export using numpy-stl.

## Data Flow (dataset generation)

1. `run_dataset.py` generates Sobol parameter matrix → saved as `dataset_params.npy`
2. For each sample, worker config JSON is written → `abaqus cae noGUI=dataset_worker.py` launched
3. `dataset_worker.py` loads params, calls `run_simulation()` from `simulation_core.py`
4. `run_simulation()` calls `modeling.assemble_cells()` for geometry, runs full FEA pipeline
5. Results saved as `dataset_results/{id}.json`; failed samples marked with `"error"` key
6. `run_dataset.py` aggregates all results into `dataset.npz` + `dataset_summary.csv`

## Key Parameters

| Variable | Default | Description |
|----------|---------|-------------|
| `l` | 10 | Cell side length (mm) |
| `h` | 20 | Extrusion height (mm) |
| `x_number` | 7 | Cells in X direction |
| `y_number` | 7 | Cells in Y direction |
| `tt` | {0.4, 1.2} | Per-cell shell thickness (mm), Sobol-discretized |
| `rr` | [2, 3] | Per-cell radius (mm), Sobol continuous |

### Dataset generation config (`run_dataset.py`)

| Config key | Default | Server preset | Description |
|------------|---------|---------------|-------------|
| `MAX_WORKERS` | 4 | 50 | Parallel Abaqus processes |
| `NUM_CPUS` | 8 | 4 | CPUs per Abaqus job (domain decomposition) |
| `MEMORY_PCT` | 30 | 1.5 | Memory limit per job (% of system RAM) |
| `SCRATCH_DIR` | None | `R:/abaqus_scratch` | RAM disk for Abaqus scratch files |

Server usage: `python run_dataset.py --server` applies the preset. Individual overrides
(e.g. `--workers 32 --cpu 4`) take precedence over the preset.

## Important Conventions

- **Python 3.10** — Active code targets Abaqus 2024. f-strings and type hints allowed in non-Abaqus scripts (run_dataset.py, generate_*.py).
- Abaqus scripts (`simulation_core.py`, `dataset_worker.py`, `main_workflow.py`) use: `from abaqus import *`, `from abaqusConstants import *`, `from caeModules import *`, `from driverUtils import *`.
- All coordinates in 2D sketch plane, extruded in Z by `h`.
- Cell boundaries indexed as: 0=right, 1=top, 2=left, 3=bottom.
- `center_offset=True` places cell centers at `(i+0.5, j+0.5)*l`.
- Section assignment uses bounding box with `tolerance_gap=0.01` to select faces per cell region.
- Post-processing classifies boundary nodes by initial COOR1/COOR2 positions.

## Archived / Ignored

- **`work_temp/`** — Archived backup of the original Abaqus 2021 / Python 2.7 scripts. **Do not modify, do not reference.** All active development is in `src/`.
- Root-level `.cae` / `.jnl` files are transient Abaqus output, not source code.
