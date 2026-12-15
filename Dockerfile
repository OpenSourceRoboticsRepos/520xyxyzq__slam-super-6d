# SLAM-Super-6D (IROS 2022) replication image.
#
# Build:  docker build -t osrr/520xyxyzq__slam-super-6d:demo .
# Demo (CPU, bundled data; pseudo-labelling with ACT + robust-PGO comparison of
#       Table I and ADD/outlier evaluation of the released Initial/Self-trained
#       DOPE predictions):
#   docker run --rm osrr/520xyxyzq__slam-super-6d:demo
# GPU (DOPE inference / fine-tuning on YCB-V images, see docker/README.md):
#   docker run --rm --gpus all --shm-size 8g -v <data>:/data \
#     osrr/520xyxyzq__slam-super-6d:demo bash docker/run_dope.sh ...
FROM python:3.8-slim

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 unzip \
    && rm -rf /var/lib/apt/lists/*

# CUDA 11.3 wheels run on Ampere GPUs (RTX 30xx) with any recent driver.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cu113 \
        torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
    && pip install gtsam==4.1.1 evo==1.15.0 numpy==1.23.5 scipy==1.10.1 \
        matplotlib==3.5.3 opencv-python-headless==4.5.5.64 \
        albumentations==1.2.1 pyquaternion==0.9.9 pyrr==0.10.3 \
        transforms3d==0.3.1 tensorboardX==2.5.1 configparser==5.0.2 \
        simplejson tqdm PyYAML gdown==4.7.3 remotezip==0.12.1 \
        "Pillow<10"

ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/slam-super-6d
COPY . /opt/slam-super-6d
RUN useradd -m -u 1000 osrr && mkdir -p /data && chown -R osrr /opt/slam-super-6d /data
USER osrr
CMD ["bash", "docker/run_demo.sh"]
