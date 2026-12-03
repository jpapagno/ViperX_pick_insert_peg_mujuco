# Use nvidia/cuda if running GPU-accelerated training (e.g., MJX, PyTorch, VLA)
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
# Set 'egl' for GPU offscreen rendering or 'osmesa' for CPU-only environments
ENV MUJOCO_GL=egl

# Install Python and required OpenGL / GLFW / EGL dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    libegl1-mesa \
    libgles2-mesa \
    libosmesa6-dev \
    libglfw3 \
    libxinerama1 \
    libxcursor1 \
    libxi6 \
    xvfb \
    x11-utils \
    x11vnc \
    novnc \
    websockify \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt requirements-part2.txt requirements-part3.txt ./
ARG INSTALL_PART2=false
ARG INSTALL_PART3=false
RUN pip3 install --no-cache-dir --upgrade pip && \
    if [ "$INSTALL_PART3" = "true" ]; then \
      pip3 install --no-cache-dir uv && \
      uv venv --python 3.12 /opt/part3 && \
      uv pip install --no-cache --python /opt/part3/bin/python --torch-backend cu128 \
        -r requirements-part3.txt; \
    elif [ "$INSTALL_PART2" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && \
      rm -rf /var/lib/apt/lists/* && \
      pip3 install --no-cache-dir uv && \
      uv venv --python 3.12 /opt/part2 && \
      uv pip install --no-cache --python /opt/part2/bin/python --torch-backend cpu \
        -r requirements-part2.txt && \
      printf '#!/bin/sh\nexec /opt/part2/bin/python "$@"\n' > /usr/local/bin/part2-python && \
      chmod +x /usr/local/bin/part2-python; \
    else \
      pip3 install --no-cache-dir -r requirements.txt; \
    fi

COPY sim_params.yaml train_config.yaml pipeline_config.yaml ./
COPY docs/part3/evaluation_config.yaml ./docs/part3/
COPY docs/part5/language_trials.yaml ./docs/part5/
COPY docs/part6_variations.yaml ./docs/
COPY src ./src

CMD ["bash"]
