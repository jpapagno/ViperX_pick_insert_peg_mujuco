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
    gcc \
    libc6-dev \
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

COPY requirements.txt ./
ARG INSTALL_PART2=false
ARG INSTALL_PART3=false
RUN pip3 install --no-cache-dir uv && \
    uv venv --python 3.12 /opt/viperx && \
    if [ "$INSTALL_PART3" = "true" ]; then \
      torch_backend=cu128; \
      ln -s /opt/viperx /opt/part3; \
    else \
      torch_backend=cpu; \
      if [ "$INSTALL_PART2" = "true" ]; then \
        ln -s /opt/viperx/bin/python /usr/local/bin/part2-python; \
      fi; \
    fi && \
    uv pip install --no-cache --python /opt/viperx/bin/python \
      --torch-backend "$torch_backend" -r requirements.txt

ENV PATH="/opt/viperx/bin:${PATH}"

COPY sim_params.yaml ./
COPY configs ./configs
COPY docs/part3/evaluation_config.yaml ./docs/part3/
COPY docs/part3/paired_instructions.yaml ./docs/part3/
COPY docs/part5/language_trials.yaml ./docs/part5/
COPY docs/part6_variations.yaml ./docs/
COPY src ./src

CMD ["bash"]
