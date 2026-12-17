# NVIDIA NGC PyTorch container: Ubuntu 24.04, Python 3.12, PyTorch 2.15 (NVIDIA build).
# Tags: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch
ARG NGC_TAG=26.11-py3
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_ROOT_USER_ACTION=ignore

# Video tooling (JAAD clips -> frames, demo .mp4s) and the runtime libs opencv-python needs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 unzip wget \
    && rm -rf /var/lib/apt/lists/*

# Install the dependencies listed in pyproject.toml, not the project itself (its source is
# bind-mounted later). pip has no option for "[project] dependencies only", so read them with
# tomllib; the dev group is installed with pip's native --group support.
WORKDIR /tmp/pbp
COPY pyproject.toml .
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        > requirements.txt \
    && pip install -r requirements.txt --group dev
WORKDIR /
