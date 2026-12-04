# The whole shop system in one image: live door, roles, visit IDs, CRM sender, raw recorder, review site.
# GPU: run with the NVIDIA container toolkit (docker run --gpus all / compose "gpus: all").
FROM python:3.11-slim-bookworm

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 tzdata curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install torch==2.13.0 torchvision==0.28.0 --index-url ${TORCH_INDEX}
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY VERSION ./
COPY config/cctv.env.example ./config/
COPY jobs ./jobs
COPY retail_analytics ./retail_analytics
COPY multicam ./multicam

# Inside the container (compose.yaml mounts them):
#   /app/config/cctv.env          -- the settings file
#   /app/multicam/data            -- everything the system writes + the live models' weights (the models pack)
#   /models                       -- yolo26s-seg.pt, yolo26x-seg.pt, ext/ (ReID code and weights; the models pack)
#   /data/retail                  -- raw recordings of both cameras (runs/raw/), the CRM sender's journal
#   /srv/cctv                     -- the site key, recorder pid/stop files
ENV CCTV_HOME=/srv/cctv \
    CCTV_AI_DIR=/srv/cctv \
    CCTV_RETAIL=/data/retail \
    CCTV_MODELS=/models \
    CCTV_EXT=/models/ext \
    CCTV_RAW_RECORDER=/app/jobs/raw_recorder.py \
    CCTV_JUPYTER=0 \
    CCTV_TUNNELS=0 \
    CCTV_SITE_HOST=0.0.0.0 \
    RA_FFMPEG=/usr/bin/ffmpeg
# No TZ here: an ENV would win over config/cctv.env (the file never overrides the environment); the time zone is TZ=
# in the settings file. CCTV_TUNNELS/CCTV_JUPYTER stay off in Docker on purpose: no cloudflared or Jupyter in the image.

RUN mkdir -p /srv/cctv /models /app/multicam/data/logs /data/retail/runs
WORKDIR /app/multicam
EXPOSE 5070

# the keeper starts and restarts every service (what runs: config/cctv.env, data/keeper_plan.json)
HEALTHCHECK --interval=2m --timeout=10s --start-period=3m \
  CMD python -c "import os,time,sys; p='/app/multicam/data/logs/keeper.heartbeat'; sys.exit(0 if os.path.exists(p) and time.time()-os.path.getmtime(p)<300 else 1)"

CMD ["python", "keeper.py"]
