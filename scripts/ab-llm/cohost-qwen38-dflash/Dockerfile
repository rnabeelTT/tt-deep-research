# syntax=docker/dockerfile:1.7-labs
# Base image for the Qwen3.8-27B DFlash2 cohost bundle: moconnor/qwen3.8-27b-QB2 (Apache-2.0), installed
# by its own install.sh on TTNN 0.81.1, plus SFPI 7.89.0 and a one-line plugin patch for tt-cohost.
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils libatomic1 zlib1g \
      libstdc++6 procps git libmpc3 libmpfr6 libgmp10 libisl23 libzstd1 && rm -rf /var/lib/apt/lists/*
COPY bundle/ /opt/qwen38/
RUN bash /opt/qwen38/install.sh || true   # stops at the SFPI check once the venv is built
ARG SFPI_SHA=de16ebb14decfa4930a6f1b75c14655330cd62653bb38d90bd108163b610b954
RUN T=/opt/qwen38/venv/lib/python3.12/site-packages/ttnn/runtime && mkdir -p $T \
 && curl -fsSL -o /tmp/sfpi.txz https://github.com/tenstorrent/sfpi/releases/download/7.89.0/sfpi_7.89.0_x86_64_debian.txz \
 && echo "$SFPI_SHA  /tmp/sfpi.txz" | sha256sum -c && tar -xJf /tmp/sfpi.txz -C $T && rm /tmp/sfpi.txz \
 && bash /opt/qwen38/install.sh && rm -rf /opt/qwen38/.uv-cache
COPY patch_plugin.py /tmp/patch_plugin.py
RUN /opt/qwen38/venv/bin/python /tmp/patch_plugin.py /opt/qwen38/venv/lib/python3.12/site-packages/vllm_tt_plugin/platform.py \
 && rm /tmp/patch_plugin.py && ln -s /opt/qwen38/venv /opt/tt-venv && mkdir -p /opt/tt-metal && chmod -R a+rX /opt/qwen38 /opt/tt-metal
ENV VENV=/opt/qwen38/venv VIRTUAL_ENV=/opt/qwen38/venv PATH=/opt/qwen38/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    TT_METAL_HOME=/opt/qwen38/venv/lib/python3.12/site-packages/ttnn TT_METAL_RUNTIME_ROOT=/opt/qwen38/venv/lib/python3.12/site-packages/ttnn \
    LD_PRELOAD=/opt/qwen38/venv/lib/python3.12/site-packages/ttnn/build/lib/_ttnncpp.so \
    PYTHONPATH=/opt/tt-metal:/opt/qwen38/extra_code:/opt/qwen38 EXTRA_MODELS_DIR=/opt/qwen38/vllm_models TT_VLLM_BUILTIN_MODELS=0 \
    ARCH_NAME=blackhole HF_HOME=/hf TT_METAL_CACHE=/cache HOME=/tmp USER=tt LOGNAME=tt
RUN python -c "import ttnn; print('ttnn', ttnn.__file__)" && grep -q _ttdr_uniproc_like /opt/qwen38/venv/lib/python3.12/site-packages/vllm_tt_plugin/platform.py
LABEL org.tenstorrent.tt-model="qwen3.8-27b-qb2-dflash" \
      org.tenstorrent.tt-model.kind="vllm-plugin" \
      org.tenstorrent.tt-model.weights="Qwen/Qwen3.8-27B" \
      org.tenstorrent.tt-model.source="moconnor/qwen3.8-27b-QB2"
