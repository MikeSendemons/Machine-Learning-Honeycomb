# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Abaqus Python 2.7 scripting project for finite element analysis of chiral honeycomb cellular structures. Generates random chiral unit cell geometries, runs explicit dynamics compression simulations, and computes effective mechanical properties (stiffness, Poisson's ratio).

## Code Architecture

Two scripts in `work_temp/`:

- **`main_workflow.py`** — Main entry point. Orchestrates the full workflow per iteration: generates random radius/thickness matrices, calls modeling functions to build geometry, assigns shell sections with per-cell thickness, applies displacement BCs, sets up self-contact, meshes, and submits Abaqus jobs. Post-processing (commented out) calculates effective stiffness `k_bar` and Poisson's ratio from history output.

- **`modeling.py`** — Geometry generation module. `single_cell_generation(r, l)` creates one chiral unit cell (4 lines forming a diamond + 4 arcs connecting to cell boundaries). `assemble_cells()` grids cells across `x_number x y_number` positions and returns aggregated geometry with per-cell boundary metadata.

## Data Flow

1. Random matrices `rr` (radius 2-3) and `tt` (thickness 1 or 2) generated per iteration
2. `assemble_cells()` converts these into global-coordinate line/arc geometry
3. Geometry drawn in Abaqus Sketch → extruded to 3D shell part
4. Per-cell shell sections assigned using `getByBoundingBox` face selection
5. Explicit Dynamics step with displacement load (U1=-10), frictionless self-contact
6. S4R/S3R shell mesh (element size 1.0), MPI job with 4 CPUs
7. Post-processing reads ODB history output, computes stiffness via least-squares and Poisson's ratio from boundary displacements

## Running

Run inside Abaqus Python 2.7 (Abaqus 2021):
```
abaqus cae noGUI=main_workflow.py
```

Or from Abaqus CAE GUI: File → Run Script.

## Key Parameters (in `main_workflow.py`)

| Variable | Default | Description |
|----------|---------|-------------|
| `l` | 10 | Cell side length |
| `h` | 20 | Extrusion height |
| `x_number` | 11 | Cells in X direction |
| `y_number` | 11 | Cells in Y direction |
| `n` | 1 | Number of random iterations |
| `tt` | random 1 or 2 | Per-cell shell thickness (mm) |
| `rr` | random 2-3 | Per-cell radius |

## Important Conventions

- **Python 2.7 syntax** — Abaqus 2021 embeds Python 2.7. No f-strings, no type hints, no `pathlib`.
- Import pattern: `from abaqus import *`, `from abaqusConstants import *`, `from caeModules import *`, `from driverUtils import *`
- All coordinates in 2D sketch plane, then extruded in Z by `h`.
- Geometry translation functions in `modeling.py` handle the `(x, y)` → `(x+dx, y+dy)` shift for grid assembly.
- Cell boundaries indexed as: 0=right, 1=top, 2=left, 3=bottom.
- `center_offset=True` places cell centers at `(i+0.5, j+0.5)*l`; `False` uses `(i, j)*l`.
- Section assignment uses bounding box with `tolerance_gap=0.01` to select faces per cell region.
- History output requests COOR1/COOR2 for node classification by initial position.
