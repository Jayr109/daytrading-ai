"""autobot: self-learning MES/MNQ day-trading research and execution system."""
import os

# One BLAS/OpenMP thread per process: research runs many processes side by side.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
