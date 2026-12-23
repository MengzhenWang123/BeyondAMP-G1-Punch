#!/usr/bin/env bash
# 2026-10-21 已验证入口：不安装包，不修改 conda 配置。
set -e
source /home/xiaoji/miniconda3/etc/profile.d/conda.sh
conda activate /home/xiaoji/miniconda3/envs/beyondamp
export TERM=xterm
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
cd /home/xiaoji/WMZ/beyondAMP
exec "$CONDA_PREFIX/bin/python" scripts/factoryIsaac/verified_python.py "$@"
