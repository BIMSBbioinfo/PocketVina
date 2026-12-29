# Linux x86_64 with NVIDIA Container Toolkit. BuildKit skips the compiler by default.
# docker build -t pocketvina .
# docker build --build-arg ENGINE=source -t pocketvina .
ARG ENGINE=prebuilt
FROM ubuntu:24.04 AS base

FROM base AS engine-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential bzip2 ca-certificates curl ocl-icd-opencl-dev
WORKDIR /engine
COPY .github/scripts/build-boost.sh .
RUN bash build-boost.sh /boost
COPY pocketvina/Makefile .
COPY pocketvina/lib/ lib/
COPY pocketvina/main/ main/
COPY pocketvina/OpenCL/ OpenCL/
RUN make STATIC_BOOST=1 BOOST_ROOT=/boost OPENCL_ROOT=/usr && ./PocketVina-GPU --version

FROM scratch AS engine-source
COPY --from=engine-builder /engine/PocketVina-GPU /PocketVina-GPU

FROM scratch AS engine-prebuilt
COPY pocketvina/PocketVina-GPU /PocketVina-GPU

FROM engine-${ENGINE} AS selected-engine

FROM base AS python
ENV PATH="/opt/venv/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates python3-venv && \
    rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/venv

FROM python AS wheel
WORKDIR /src
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE ./
COPY pocketvina/*.py pocketvina/
COPY --from=selected-engine /PocketVina-GPU pocketvina/PocketVina-GPU
COPY pocketvina/io/ pocketvina/io/
COPY pocketvina/OpenCL/ pocketvina/OpenCL/
COPY LICENSES/*_LICENSE LICENSES/
COPY pocketvina/viewer/*.js pocketvina/viewer/*.css pocketvina/viewer/README.md pocketvina/viewer/
COPY pocketvina/viewer/molstar-pv-5.13.1/ pocketvina/viewer/molstar-pv-5.13.1/
RUN python -m pip wheel --no-deps --wheel-dir /wheels .

FROM python AS runtime
# The toolkit provides the host driver and nvidia-smi. Use Ubuntu's OpenCL loader.
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        clinfo ocl-icd-libopencl1 libxrender1 libxext6 libfontconfig1 libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/* && mkdir -p /etc/OpenCL/vendors && \
    echo libnvidia-opencl.so.1 > /etc/OpenCL/vendors/nvidia.icd
RUN --mount=from=wheel,source=/wheels,target=/wheels \
    python -m pip install --no-cache-dir "$(ls /wheels/pocketvina-*.whl)[app]" \
        fastapi uvicorn python-multipart boto3 loguru && \
    python -m pip check && pocketvina --version && \
    python -c "from pocketvina import workspace; workspace._assets('inline')"

# Retry transient GitHub release download failures. The CLI verifies the archive on each attempt.
RUN for delay in 0 5 15; do \
        sleep "$delay" && pocketvina setup p2rank --dir /opt/pocketvina && exit 0; \
    done; exit 1
ENV P2RANK_HOME=/opt/pocketvina/p2rank-2.5.1

WORKDIR /app
COPY app/ app/
# A source checkout may include the optional, untracked FastAPI service.
COPY fastap[i] fastapi/
COPY example/ example/
COPY README.md LICENSE ./
# Ubuntu 24.04 includes an unprivileged user with a writable home for kernel caches.
RUN chown ubuntu:ubuntu /app
USER ubuntu
CMD ["python3"]
