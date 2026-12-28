# FinetuningTasks

Certain fine-tuning, quantization, and pruning tasks built with Hugging Face (`transformers`, `trl`, `peft`, `datasets`, `accelerate`, `bitsandbytes`, `evaluate`) and PyTorch (CUDA 12.4), managed with [PDM](https://pdm-project.org/).

## Project Structure

```text
FinetuningTasks/
├── .devcontainer/
│   ├── Dockerfile
│   └── devcontainer.json
├── src/
│   └── finetuning_tasks/
│       ├── __init__.py
│       └── notebooks/
│           ├── DeqcodeQuantumFinetuningSFT.ipynb
│           └── PruningVeto.ipynb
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

## Local PDM Usage

```powershell
py -3.12 -m pdm install --group :all
py -3.12 -m pdm run python -m ipykernel install --user --name finetuning-tasks --display-name "Python (finetuning-tasks)"
```
