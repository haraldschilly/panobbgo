#!/bin/sh
# Run a command niced, on at most 6 cores and 8 GB (cgroup), one BLAS thread per process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec systemd-run --user --scope -q -p CPUQuota=600% -p MemoryMax=8G -p MemorySwapMax=0 nice -n 10 ionice -c3 "$@"
