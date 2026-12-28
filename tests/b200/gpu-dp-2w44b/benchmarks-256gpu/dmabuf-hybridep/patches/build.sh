#!/bin/bash
# Rebuild hybrid_ep_cpp from the image's DeepEP (de0dd11) + PR #724 + PR #750 (DMA-BUF fallback).
set -e
rm -rf /tmp/DeepEP; cp -a /opt/Megatron-Bridge/DeepEP /tmp/DeepEP; cd /tmp/DeepEP
git -c user.name=x -c user.email=x@x am -q /patches/*.patch
grep -q ibv_reg_dmabuf_mr csrc/hybrid_ep/buffer/internode_doca.cu
mkdir -p /tmp/stubs; for l in libcuda libnvidia-ml; do [ -e /usr/lib/x86_64-linux-gnu/$l.so.1 ] || ln -sf /usr/local/cuda/lib64/stubs/$l.so /tmp/stubs/$l.so.1; done
export HYBRID_EP_MULTINODE=1 TORCH_CUDA_ARCH_LIST=10.0 MAX_JOBS=${MAX_JOBS:-32} LIBRARY_PATH=/tmp/stubs:/usr/local/cuda/lib64/stubs
start=$(date +%s); python setup.py build_ext > /tmp/deepep-build.log 2>&1 || { grep -E "error|cannot find|undefined" /tmp/deepep-build.log | head; exit 1; }
SO=$(find build -name "hybrid_ep_cpp*.so" -newer /patches/build.sh | head -1)
echo "built $SO in $(( $(date +%s)-start ))s, dmabuf symbols: $(nm -D $SO | grep -c ibv_reg_dmabuf_mr)"
DST=$(python -c 'import importlib.util;print(importlib.util.find_spec("hybrid_ep_cpp").origin)')
cp $DST /tmp/hybrid_ep_cpp.orig.so; cp $SO $DST; echo "installed to $DST"
