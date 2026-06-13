# CIFAR-10 Generative Models Project Design

## 1. Project Goal

Build a portfolio-quality, reproducible comparison of two image generation
approaches on CIFAR-10:

1. A UNet-based denoising diffusion probabilistic model (DDPM).
2. A LLaMA-style autoregressive Transformer over image tokens.

The project should demonstrate model implementation, debugging, experiment
design, GPU optimization, quantitative evaluation, testing, and open-source
documentation. It must run on a single RTX 4060 Laptop GPU with 8 GB VRAM.

The repository will clearly distinguish:

- upstream implementations and papers used as references;
- the original course reproduction;
- fixes, experiments, and engineering work completed in this project.

## 2. Success Criteria

The first public release is complete when:

- both models can train, resume, sample, and evaluate from documented commands;
- default configurations run within 8 GB VRAM;
- the autoregressive dataset preserves image boundaries and uses a dedicated
  beginning-of-sequence token;
- diffusion sampling uses the EMA model in evaluation mode;
- both models have reproducible seeds and machine-readable configurations;
- FID and KID are measured with the same evaluation pipeline;
- README files report parameters, peak VRAM, throughput, generation speed, and
  training time;
- a small ablation demonstrates the effect of fixing autoregressive data
  boundaries and the BOS token;
- smoke tests and GitHub Actions pass;
- the Git repository excludes datasets, checkpoints, complete logs, caches,
  old report drafts, and the existing archive.

## 3. Repository Scope

The public repository will contain:

```text
cifar10-generative-models/
|-- README.md
|-- README_zh.md
|-- LICENSE
|-- requirements.txt
|-- .gitignore
|-- .github/
|   `-- workflows/
|       `-- tests.yml
|-- configs/
|   |-- ddpm_8gb.yaml
|   |-- llama_ar_8gb.yaml
|   |-- llama_ar_legacy.yaml
|   `-- llama_ar_fixed.yaml
|-- src/
|   |-- ddpm/
|   |-- autoregressive/
|   |-- data/
|   `-- evaluation/
|-- scripts/
|   |-- train_ddpm.py
|   |-- train_ar.py
|   |-- sample.py
|   `-- evaluate.py
|-- tests/
|-- assets/
|   |-- samples/
|   `-- curves/
|-- reports/
`-- docs/
```

Only the three final reports will be retained in `reports/`. A small number of
representative sample grids and plots will be retained in `assets/`.

The following will not be committed:

- CIFAR-10 data;
- model checkpoints;
- complete training outputs and TensorBoard event files;
- Python caches and local environments;
- `test_code.zip`;
- the three earlier PDF drafts.

Checkpoints may be published later through GitHub Releases.

## 4. Architecture

### 4.1 Configuration

YAML files will contain model, data, training, sampling, logging, and evaluation
settings. Configurations will be validated before allocating the model or GPU.
Resolved configurations will be copied into each run directory.

The scripts will accept a configuration path plus a small set of command-line
overrides. This avoids duplicating training code for different experiments.

### 4.2 DDPM Package

`src/ddpm/` will contain:

- sinusoidal timestep embeddings;
- residual, attention, downsampling, and upsampling blocks;
- the UNet noise predictor;
- forward diffusion and epsilon-prediction loss;
- DDPM sampling;
- optional DDIM sampling for faster previews and evaluation;
- an EMA helper with explicit train/evaluation state handling.

Training, sampling, and checkpoint I/O will be separate modules. The final and
latest checkpoints will be saved even when the requested step count is not an
exact multiple of the checkpoint interval.

### 4.3 Autoregressive Package

`src/autoregressive/` will contain:

- RMSNorm;
- rotary positional embeddings;
- causal self-attention;
- SwiGLU feed-forward blocks;
- the LLaMA-style decoder-only Transformer;
- temperature and top-k sampling.

The project will describe this accurately as a "LLaMA-style Transformer", not
as a complete reproduction of LLaMA 3. Grouped-query attention and KV caching
are outside the first release unless required to meet generation-time goals.

### 4.4 Data Package

`src/data/` will own CIFAR-10 downloading, transforms, serialization, and data
loaders.

For the autoregressive model:

- every example corresponds to exactly one image;
- a dedicated BOS token with ID 256 precedes the RGB values;
- pixel values remain IDs 0 through 255;
- the vocabulary size is 257;
- the input is `[BOS, p0, ..., p766]`;
- the target is `[p0, ..., p767]`;
- BOS is discarded before reconstructing the generated image.

The fixed format prevents random windows from crossing image boundaries and
prevents a real pixel value from being used as a start token.

The legacy ablation will preserve the original continuous-stream behavior in
an isolated dataset class. It will not be the default path.

### 4.5 Evaluation Package

`src/evaluation/` will provide one interface for:

- FID;
- KID;
- parameter count;
- peak allocated VRAM;
- training throughput;
- sampling throughput and wall-clock time.

Both models will use the same real CIFAR-10 reference split, image range,
sample count, preprocessing, random seeds, and metric implementation.

## 5. Data and Execution Flow

### 5.1 Training

1. The script loads and validates YAML configuration.
2. Global random seeds and deterministic settings are applied.
3. The run directory and resolved configuration are created.
4. CIFAR-10 and the selected model are initialized.
5. Training uses AMP and TF32 where supported.
6. Metrics, timing, and peak VRAM are recorded.
7. Latest and best checkpoints are saved atomically.
8. Training can resume from a complete checkpoint.
9. A final checkpoint and sample grid are written on normal completion.

### 5.2 Sampling

Sampling loads the model configuration embedded in the checkpoint rather than
depending on manually repeated architecture arguments.

DDPM sampling uses EMA weights and evaluation mode. Autoregressive sampling
starts from BOS and removes it before image reconstruction.

### 5.3 Evaluation

Evaluation generates a fixed number of images into a temporary or ignored
output directory, computes metrics, and writes a JSON result file. README
tables and plots will be derived from these saved results rather than manually
typed values.

## 6. RTX 4060 8 GB Strategy

The default local settings will use:

- CUDA AMP;
- TF32 matrix multiplication;
- `optimizer.zero_grad(set_to_none=True)`;
- fused AdamW where supported;
- configurable gradient accumulation;
- conservative data-loader worker defaults for Windows;
- explicit peak-memory reporting.

Measured prototype throughput on the target laptop:

| Workload | Prototype setting | Measured training estimate |
| --- | --- | --- |
| DDPM | batch 128, AMP | about 2.4 hours for 40k training steps |
| DDPM previews | 64 images, 1000 DDPM steps | about 31 seconds per preview |
| LLaMA-style AR | batch 32, BF16 | about 3.2 hours for 50k steps |

End-to-end targets include loading, checkpointing, previews, and evaluation:

- DDPM baseline: approximately 3 to 4 hours;
- autoregressive baseline: approximately 4 to 5 hours;
- extended runs: up to 24 hours per model.

Batch 32 is the default autoregressive batch size because the measured batch
64 configuration has lower throughput on this GPU.

Cloud training is optional. The total cloud budget is capped at approximately
100 CNY and will be used only for extended training or ablation runs after the
local smoke tests pass.

## 7. Experiment Plan

### 7.1 Baselines

Train one corrected DDPM baseline and one corrected autoregressive baseline.
Record:

- final and best validation losses where applicable;
- FID and KID;
- parameter count;
- peak VRAM;
- training throughput;
- total training time;
- generation time.

### 7.2 Required Ablation

Compare the autoregressive data pipelines:

1. Legacy continuous pixel stream with random windows and pixel value 127 as
   the generation prefix.
2. Image-aligned samples with a dedicated BOS token.

The models should otherwise use matching architecture, optimization, token
budget, and evaluation settings. The ablation may use shorter runs than the
final baseline but must use the same step count for both variants.

### 7.3 Optional Extension

If time remains, compare DDPM sampling with DDIM at several sampling-step
counts. This extension is lower priority than the required autoregressive
ablation and the common evaluation pipeline.

## 8. Reliability and Error Handling

The scripts will fail early with actionable messages for:

- missing or invalid configuration values;
- incompatible image and sequence sizes;
- unavailable checkpoints;
- checkpoint/model configuration mismatches;
- unsupported devices or precision modes;
- missing metric dependencies.

CUDA out-of-memory errors will report the active batch size and suggest a
smaller batch or gradient accumulation. Interrupted runs will retain the most
recent complete checkpoint.

## 9. Testing

CPU-friendly tests will cover:

- UNet input/output shape;
- diffusion coefficient extraction and loss shape;
- each supported diffusion prediction mode;
- causal attention behavior;
- RoPE shape and device movement;
- one-image-per-example autoregressive data alignment;
- BOS input and target alignment;
- BOS removal during image reconstruction;
- checkpoint save/load round trips;
- one or two optimizer steps for each model;
- configuration validation.

GitHub Actions will run tests and basic static checks without downloading full
training data or requiring a GPU.

Before each full run, a local smoke configuration will train and sample for a
few steps on a small dataset subset.

## 10. Documentation and Portfolio Presentation

`README.md` will be the concise English landing page. `README_zh.md` will
provide a fuller Chinese explanation.

The landing page will include:

- project motivation and task definition;
- a side-by-side sample comparison;
- architecture and data-flow diagrams;
- quantitative result tables;
- 8 GB GPU training cost;
- exact reproduction commands;
- a section titled "My Contributions";
- limitations and future work;
- references and attribution.

The contribution section will explicitly describe the boundary-aware
autoregressive dataset, dedicated BOS token, corrected EMA sampling, unified
evaluation, 8 GB optimization, tests, and experiment analysis.

## 11. Attribution and License

The codebase will preserve required notices from upstream projects and link to
the referenced DDPM implementation, nanoGPT, minGPT, and relevant papers.
Copied or adapted modules will be identified in file headers or documentation.

The repository license will only be selected after checking compatibility with
the upstream source licenses. MIT is preferred if all inherited code permits
it.

## 12. Delivery Stages

1. Repository cleanup and public project structure.
2. Shared configuration and utility layer.
3. DDPM migration, fixes, tests, and smoke run.
4. Autoregressive migration, data fixes, tests, and smoke run.
5. Unified sampling and evaluation.
6. Local baseline training.
7. Required ablation, using cloud compute only if useful.
8. Result plots, final reports, README files, and GitHub release preparation.

The first release does not require a web application, pretrained weight hosting,
distributed training, or a large model. Those additions would distract from
the reproducible comparison and are intentionally out of scope.
