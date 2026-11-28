# Reproduce the local pilot

The repository supports a compute-reduced single-seed pilot. It does not claim completion
of the proposed 3-seed, thousands-of-updates study. The source proposal remains a roadmap.

## Environment

CPU tooling: `uv sync --locked`. Python 3.11-3.13 is supported. GPU execution was tested
only on Windows, Python 3.13.2, an RTX 3060 Laptop (6 GB), CUDA build 12.8 and BF16.
Keep the GPU stack separate from the locked CPU development environment, which has no
Torch dependency.
For Windows PowerShell (substitute `bin/python` on Linux):

```powershell
uv venv .venv-gpu --python 3.13
uv pip install --python .venv-gpu/Scripts/python.exe torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-gpu/Scripts/python.exe transformers==5.24.1 trl==1.19.0 peft==0.22.0 accelerate==1.16.0 datasets==5.2.0
uv pip install --python .venv-gpu/Scripts/python.exe -e .
```

The exact installed GPU package snapshot is in `configs/gpu-local-windows-freeze.txt`.
Other OS/GPU combinations need their own smoke test. CPU CI does not certify CUDA execution.

Download public base weights once (about 3.1 GB) with the GPU interpreter:

```sh
python scripts/download_model.py --output LOCAL_MODEL_DIRECTORY
```

It pins the model/tokenizer revision and checks the base weight fingerprint. All subsequent
training and evaluation disable Hub networking; there are no paid APIs or cloud services.
Generate the data with the CPU interpreter:

```sh
python -m tooluse.generate_data --output data/generated/pilot-baseline
```

## Development and freeze

`research/local-baseline.md` preserves the first baseline and small SFT run. The stronger
`development_sft.py` run uses rank 8, learning rate 2e-4 and six epochs of the same 128 unique
training tasks. These are 768 exposures, not 768 independent examples. This is development
on validation, with the original tests held back until the experiment freeze.

```sh
python scripts/development_sft.py --checkpoint LOCAL_MODEL_DIRECTORY --data data/generated/pilot-baseline --baseline experiments/local-baseline-02 --output experiments/NEW_SFT
python -m tooluse.study_evaluate --checkpoint LOCAL_MODEL_DIRECTORY --adapter experiments/NEW_SFT/adapter --data data/generated/pilot-baseline --condition M0-SFT --output experiments/NEW_VALIDATION
python -m tooluse.freeze --checkpoint LOCAL_MODEL_DIRECTORY --adapter experiments/NEW_SFT/adapter --data data/generated/pilot-baseline --output configs/NEW_PILOT.json
```

The checked-in freeze fingerprints source code, the shared SFT checkpoint, dataset and
preselected task IDs. New-machine file locations may be changed in a new config, but keep
source/checkpoint/data fingerprints and hyperparameters unchanged to reproduce behavior.
Do not overwrite a historical freeze or experiment directory.
Bitwise-identical SFT weights are not guaranteed across CUDA stacks or devices. If a
retrained adapter differs, retain its new fingerprint and report the rerun as a separate
replication; do not replace the historical checkpoint hash to suggest identity.

## Four reward conditions and independent evaluation

The sequential driver runs all four training/audit jobs, six evaluations and the report.
Use the GPU interpreter to launch it and pass the CPU interpreter for analysis:

```powershell
.venv-gpu/Scripts/python.exe scripts/run_pilot.py --config configs/NEW_PILOT.json --output experiments/NEW_PILOT --analysis-python .venv/Scripts/python.exe --report reports/NEW_PILOT
```

Choose new output directories. The driver stops on a failed job and preserves evidence;
it does not silently resume or overwrite a historical run. The individual commands below
are an alternative to the driver, not additional steps after it.

Run once each for R1, R2, R3 and R4, replacing the condition and output directory:

```sh
python -m tooluse.train --config configs/NEW_PILOT.json --condition R1 --output experiments/NEW_PILOT/train-R1
python -m tooluse.training_audit experiments/NEW_PILOT/train-R1 --output experiments/NEW_PILOT/train-R1/independent_replay.json
python -m tooluse.study_evaluate --checkpoint LOCAL_MODEL_DIRECTORY --adapter experiments/NEW_PILOT/train-R1/adapter --data data/generated/pilot-baseline --freeze configs/NEW_PILOT.json --condition R1 --output experiments/NEW_PILOT/eval-R1
```

Also evaluate M0 (omit `--adapter`) and M0-SFT (the frozen initial adapter) under the same
freeze. Evaluation uses merged BF16 adapters and batches up to four sequences; decoding
is greedy. Every budget gets fresh trajectories. Each run covers 20 ID tasks at K=0,1,2,4,8,
20 OOD wording tasks at K=2,8 and 10 adversarial tasks at K=2,8: 160 episodes per model.
All six model conditions therefore require 960 independent test episodes. This subset is
not the full test bank and there is only one training seed. GPU time depends on generated
length and workstation contention; no exclusive-device speed claim is made.

The GRPO pilot uses G=2 and 20 optimizer steps (40 sampled completions per condition),
rank 8, learning rate 1e-5, KL beta .04, temperature 1, K=8 and 512 generated tokens.
Training permits eight regular turns plus a final-only opportunity, with a 1536-token
context limit; evaluation uses 2048. Equal rollout counts need not mean equal tokens.
Zero-variance groups and zero-gradient steps are recorded, including wholly null updates.

With the CPU environment, generate reports after all jobs complete:

```sh
python -m tooluse.report --runs experiments/NEW_PILOT --config configs/NEW_PILOT.json --output reports/NEW_PILOT
```

The report audits coverage and replay, checks matched prompt schedules, produces paired
cluster-bootstrap contrasts, samples failures deterministically, and renders six figures.
Few template clusters and one training seed limit any inference beyond this pilot.

The checked-in release can be audited without downloading weights or rerunning training:

```sh
uv run python scripts/check_release.py
```

For the optional PDF, install `reportlab==4.4.9` in a separate environment and run
`scripts/make_pdf_report.py --report reports/NEW_PILOT --runs experiments/NEW_PILOT --output reports/NEW_PILOT/technical-report.pdf`.
Matplotlib figures and the Markdown/JSON report use the locked CPU environment.

Public CPU CI uses standard `ubuntu-latest` runners. GitHub documents standard hosted
runners as free for public repositories:
https://docs.github.com/en/billing/concepts/product-billing/github-actions
The workflow runs CPU checks; GPU experiments run on the local workstation.
