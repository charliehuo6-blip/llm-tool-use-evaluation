# Compute requirements

## Executed local pilot

The pilot ran on an RTX 3060 Laptop with 6144 MiB VRAM. The exercised Windows/CUDA
environment is recorded in [the reproduction guide](reproduction.md) and
`configs/gpu-local-windows-freeze.txt`. The CPU verification environment is separate
from the GPU training environment. No paid APIs or cloud compute were used.

The model revision, adapter fingerprints, task cohorts and training settings are recorded
in `configs/local-pilot-v1.json`. Base weights and adapter binaries are not distributed.
Runtime and memory measurements are reported in the technical report and run manifests.
The workstation was used interactively, so recorded times are not exclusive-device benchmarks.

## Larger-study planning

Additional training seeds and longer schedules require a fresh feasibility measurement.
Resource planning should account for model loading, training, independent budgeted
evaluation, checkpoint storage and interrupted-job recovery. Increasing available GPU
memory does not by itself resolve the zero-advantage groups observed in this pilot.

For a different machine or scheduler, record the GPU model and VRAM, driver and CUDA
versions, software environment, wall-time limit, storage and model-download arrangements.
Validate checkpoint save/reload and measure throughput with the intended configuration
before estimating the full run time. See [the GPU smoke plan](gpu-smoke-plan.md).
