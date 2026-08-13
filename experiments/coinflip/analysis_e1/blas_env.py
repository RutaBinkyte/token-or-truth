"""Import this FIRST (before numpy/scipy/sklearn/torch) in every entry-point
script. OpenBLAS on this machine defaults to num_threads=12 (one BLAS thread
pool PER CALL). joblib's threading backend then runs 12 concurrent Python
threads, each making BLAS calls that themselves spawn up to 12 threads -> up
to ~144 threads fighting over 12 physical cores. Observed effect: a single
logreg fit that takes ~1s in isolation took 15-27s under this oversubscription.
Pinning each BLAS call to 1 thread lets joblib's N threads map cleanly onto
the physical cores instead of thrashing.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
