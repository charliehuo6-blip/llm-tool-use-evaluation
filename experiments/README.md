# Evidence and run contracts

`verification/` stores actual local engineering outputs. A scripted demo is not a model run.
`local/` is ignored scratch output. `local-gpu-smoke-01/` records a failed engineering gate;
`local-gpu-smoke-02/` contains a successful actual five-step GRPO smoke, training logs and
independent replay. These are training diagnostics, not held-out model evaluation results.

Before formal model runs, extend and validate the manifest to include:

- run_id, kind (baseline/SFT/GRPO/evaluation), status, error, start/end UTC;
- source commit and dirty state; dataset/config SHA-256; model/tokenizer revision;
- chat-template hash; common starting checkpoint hash; checkpoint output/hash;
- Torch/TRL/Transformers/PEFT versions; CUDA, GPU, runtime image and hardware;
- train/evaluation/sampling seeds; selected task IDs/order and split;
- planned and actual optimizer steps, prompt groups, rollouts and generated tokens;
- actual wall time, peak VRAM, throughput, truncation and zero-variance-group rates;
- C/N/V/D, validation metrics, loss and gradient/update diagnostics;
- explicit observed episode failures versus infrastructure-missing tasks.

Complete manifests record values verified against the corresponding artifacts. Missing
measurements remain explicitly unavailable. The scripted demo supplies no model-token
or model-runtime measurements.

## Publication paths

Local filesystem prefixes in engineering text logs and verification commands are represented
by `<project>`, `<gpu-env>` and `<check-env>`. Command arguments, test outcomes, timestamps
and experimental measurements are retained. These placeholders identify locations; they
are not literal paths used for the original runs.

Historical `source_sha256` inventories describe files at the time of each verification run.
They are retained as recorded and are not checksums of subsequently edited documentation.
The executed pilot configuration continues to verify its training, evaluation and analysis sources.
