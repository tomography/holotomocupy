#!/bin/bash
# Run on tomo5.  NGPU=4 ./run.sh [config]
cd "$(dirname "$0")"
NGPU=${NGPU:-4}
export PATH=$HOME/miniforge3/envs/holotomocupy/bin:$PATH
export PYTHONPATH=$(cd ../../src && pwd)${PYTHONPATH:+:$PYTHONPATH}
mpiexec -n $NGPU ./set_affinity_gpu.sh python step0.py ${1:-config_step0.conf}
