# warehouse-sim

Testing robot perception in simulated warehouses built from drawings.

A floor plan goes into [SheetZero](https://sheetzero.tenthdaylabs.com) and comes out as a
labelled, collision-ready USD scene. This repo loads that scene into NVIDIA Isaac Sim,
drops a mobile robot with a camera, and scores what the robot's perception sees against the
simulator's ground truth, the labels carried from the drawing.

Part of [Tenth Day Labs](https://tenthdaylabs.com).

## Layout
- `model.usd` — a sample warehouse exported from SheetZero (walls, racks, doors, each
  carrying a `semantic_class` label).
- `run.py` — step 1: load the scene, confirm the labels, render one aisle view.

## Run (on an NVIDIA GPU with Isaac Sim installed)
    conda run -n isaac python run.py

Outputs land in `out/`.

## Status
Work in progress. Step 1 (load and inspect) first; colliders, robot and perception scoring follow.
