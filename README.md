# FinetuningTasks

## Unified Experiment Pipeline

Run every ecommerce experiment through one JSON-driven entry point:

```bash
python -m finetuning_tasks.experiments.pipeline configs/ecommerce_experiments.json
```

Run with an inline JSON object:

```bash
python -m finetuning_tasks.experiments.pipeline '{"experiments":"exp01_tfidf_logreg","seed":42}'
```

The pipeline uses sklearn `StratifiedKFold` as the only train/test splitter
for TF-IDF, encoder fine-tuning, and SFT. There is no separate holdout split or
validation split: each fold provides the train and held-out test rows. The
reported score is macro F1, with its fold mean and spread saved in
`data/outputs/<experiment>/metrics.json`. Each fold's macro F1 is also saved
separately in `data/outputs/<experiment>/fold_XX/metrics.json`.

The three flat experiment files are run through the pipeline without `argparse`:

```python
from finetuning_tasks.experiments.pipeline import ExperimentPipeline

pipeline = ExperimentPipeline("configs/ecommerce_experiments.json")
results = pipeline.run("all")

# Run only selected experiments across all configured folds.
results = pipeline.run(["exp01_tfidf_logreg"])

# Notebook-friendly conditional trigger.
results = pipeline.run_if(True, "exp02_encoder_finetune")
```

Certain fine-tuning, quantization, and pruning tasks built with Hugging Face (`transformers`, `trl`, `peft`, `datasets`, `accelerate`, `bitsandbytes`, `evaluate`), `unsloth`, `xformers`, and PyTorch (CUDA 12.4), managed with [PDM](https://pdm-project.org/).

## Project Structure

```text
FinetuningTasks/
├── .devcontainer/
│   ├── Dockerfile
│   └── devcontainer.json
├── src/
│   └── finetuning_tasks/
│       ├── experiments/
│       │   ├── pipeline.py
│       │   ├── data_utils.py
│       │   ├── compare_results.py
│       │   ├── exp01_tfidf_logreg.py
│       │   ├── exp02_encoder_finetune.py
│       │   └── exp03_unsloth_sft.py
│       └── notebooks/
│           ├── DeqcodeQuantumFinetuningSFT.ipynb
│           ├── PruningVeto.ipynb
│           └── experiments.ipynb
├── configs/
│   └── ecommerce_experiments.json
├── tests/
    └── test_experiment_pipeline.py
├── .dockerignore
├── .gitignore
├── pdm.lock
└── pyproject.toml
```

## Build and Run

```powershell
# Build image
docker build -f .devcontainer/Dockerfile -t finetuning-tasks:latest .

# Run container with GPU, workspace mounted, and persistent Hugging Face cache
docker run --rm -it --gpus all --shm-size=8g --name finetuning-tasks `
  -p 8888:8888 `
  -v "${PWD}:/workspace" `
  -v "hf-cache:/root/.cache/huggingface" `
  finetuning-tasks:latest

# Launch JupyterLab inside the container
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root

# Run as dev container (CLI)
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . bash
```

## Run in Debug Mode

```powershell
# Start container detached with ptrace enabled and debugpy port 5678 exposed
docker run -d --gpus all --shm-size=8g --name finetuning-tasks `
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined `
  -p 8888:8888 -p 5678:5678 `
  -v "${PWD}:/workspace" `
  -v "hf-cache:/root/.cache/huggingface" `
  finetuning-tasks:latest sleep infinity

# Open an interactive shell inside the running container
docker exec -it finetuning-tasks bash

# Run a Python script under debugpy (attach from VS Code on localhost:5678)
docker exec -it finetuning-tasks python -m debugpy --listen 0.0.0.0:5678 --wait-for-client <script.py>
```

## PDM Lockfile (Linux container target)

```powershell
py -3.12 -m pdm lock --group :all --platform linux --python "==3.12.*" --implementation cpython
py -3.12 -m pdm install --group :all
py -3.12 -m pdm run python -m ipykernel install --user --name finetuning-tasks --display-name "Python (finetuning-tasks)"
```
