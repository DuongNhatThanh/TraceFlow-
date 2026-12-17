FROM nvidia/cuda:12.6.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

RUN apt-get update && \
    apt-get install -y ffmpeg curl git bash build-essential python3 python3-pip && \
    ln -s /usr/bin/python3 /usr/bin/python && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY src/ /app/
RUN pip install --no-cache-dir -e .

RUN mkdir -p /checkpoints
COPY assets/checkpoints/download_ckpts.sh /checkpoints/download_ckpts.sh
RUN chmod +x /checkpoints/download_ckpts.sh && \
    cd /checkpoints && \
    bash download_ckpts.sh
