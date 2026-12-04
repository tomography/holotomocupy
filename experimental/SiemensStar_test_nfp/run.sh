#!/bin/bash
# Run from this folder, in the holotomocupy env, 4 GPUs.  ./run.sh [config]
mpiexec -n 3 ./set_affinity_gpu.sh python step0.py config_step0.conf
