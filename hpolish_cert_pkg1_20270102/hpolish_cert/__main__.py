"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
