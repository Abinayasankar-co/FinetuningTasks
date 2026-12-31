FROM python:3.12-slim AS builder

# =====================================
# Environment configuration
# =====================================
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PDM_CHECK_UPDATE=false \
    PDM_VENV_IN_PROJECT=true

# =====================================
# Install system dependencies
# =====================================
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# =====================================
# Install PDM
# =====================================
RUN pip install --no-cache-dir pdm

# =====================================
# Working directory
# =====================================
WORKDIR /workspace

# =====================================
# Copy dependency files
# =====================================
COPY pyproject.toml pdm.lock ./

# =====================================
# Install dependencies from lock file (includes dev group: Jupyter & ipykernel)
# Use higher timeout & BuildKit cache mount for large CUDA wheels
# =====================================
RUN --mount=type=cache,target=/root/.cache/pdm \
    pdm config request_timeout 300 \
    && pdm install --frozen-lockfile --no-self --group :all

# =====================================
# Register Jupyter kernel inside the venv so it travels into runtime stage
# =====================================
RUN /workspace/.venv/bin/python -m ipykernel install \
    --prefix=/workspace/.venv \
    --name finetuning-tasks \
    --display-name "Python (finetuning-tasks)"

# =====================================
# Final runtime stage (drops PDM cache & build-essential)
# =====================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PDM_CHECK_UPDATE=false \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    WANDB_DISABLED=true

RUN apt-get -o Acquire::Retries=5 -o Acquire::http::Timeout=120 update \
    && apt-get -o Acquire::Retries=5 -o Acquire::http::Timeout=120 install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    libgomp1 \
    gcc \
    libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Place venv outside /workspace so bind mounts do not shadow it
COPY --from=builder /workspace/.venv /opt/venv

# Rewrite hardcoded /workspace/.venv paths in scripts, pyvenv.cfg, and Jupyter kernelspec
RUN grep -rlI '/workspace/.venv' /opt/venv/bin /opt/venv/pyvenv.cfg /opt/venv/share/jupyter/kernels | xargs -r sed -i 's|/workspace/.venv|/opt/venv|g' \
    && /opt/venv/bin/python -m ipykernel install --prefix=/usr/local --name finetuning-tasks --display-name "Python (finetuning-tasks)" \
    && /opt/venv/bin/python -c "import json, pathlib; p=pathlib.Path('/opt/venv/share/jupyter/kernels/python3/kernel.json'); d=json.loads(p.read_text()); d['argv'][0]='/opt/venv/bin/python'; p.write_text(json.dumps(d, indent=1))"

ENV JUPYTER_PATH=/opt/venv/share/jupyter

EXPOSE 8888

CMD ["/bin/bash"]
