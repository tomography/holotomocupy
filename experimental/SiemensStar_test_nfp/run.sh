#!/bin/bash
# Run from this folder, in the holotomocupy env, 4 GPUs.  ./run.sh [config]
mpiexec -n 4 ./set_affinity_gpu.sh python step0.py ${1:-config_step0.conf}
