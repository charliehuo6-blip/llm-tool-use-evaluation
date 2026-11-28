# Third-party attribution

Original environment, generator, evaluation, orchestration and analysis code: Apache-2.0.
Synthetic records are generated for this project. No external research implementation, proprietary dataset or base weights are vendored.

The CPU lock installs pytest (MIT), Ruff (MIT), Hatchling/build dependencies, Matplotlib
(its project license), Pillow (MIT-CMU), NumPy and transitive dependencies. Dependencies
are installed from their package distributions rather than bundled in this repository.

The public [Qwen2.5-1.5B-Instruct base](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
is Apache-2.0, pinned to revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
Its LICENSE was downloaded and fingerprinted with the weights. Base weights are stored
outside the repository. Generated LoRA adapters remain local and Git-ignored; commands
for reconstructing them and their SHA-256 fingerprints are supplied.

Installed GPU package license metadata was checked on 2026-11-27: Torch is BSD-3-Clause;
Transformers, TRL, PEFT, Accelerate and Datasets identify Apache licenses. The exact tested
versions are in `configs/gpu-local-windows-freeze.txt`. This environment is separate from
the CPU lock. Optional PDF rendering uses ReportLab; it is not bundled in the source release.

See `research/references.md` for upstream links and the scope of literature verification.
This project does not claim endorsement by Qwen, Hugging Face, or the cited paper authors.
