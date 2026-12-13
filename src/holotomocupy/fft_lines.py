"""Build and call the fused fp32 kernels (cuda/*.cu on cuda/fft_lines.cuh, cuFFTDx).

An FFT of length N is done as R cuFFTDx FFTs of a native length M, N = R * M (R <= 16, R = 1 for a
native N).  A whole line sits in shared memory, so N is limited to ~20k on an A100.

Environment (optional): MATHDX_ROOT (mathDX install), NVCC, CUFFTDX_SM (default: current GPU),
CUFFTDX_SO_DIR (where built .so files are cached, default cuda/).
"""
import ctypes
import functools
import os
import pathlib
import subprocess

from .logger_config import logger

_HERE = pathlib.Path(__file__).parent / "cuda"
_MATHDX = pathlib.Path(os.environ.get(
    "MATHDX_ROOT", "/local/vnikitin/nvidia-mathdx-25.12.1-cuda13/nvidia/mathdx/25.12"))
_NVCC = os.environ.get("NVCC", "nvcc")
_SO_DIR = pathlib.Path(os.environ.get("CUFFTDX_SO_DIR", str(_HERE)))


@functools.lru_cache()
def native_sizes():
    """Sizes cuFFTDx supports natively: its database has one file per size."""
    d = _MATHDX / "include" / "cufftdx" / "database"
    return sorted(int(f.name.split('_')[1]) for f in d.glob('fft_*_fp32_fwd.hpp.inc'))


def smallest_native(n):
    """Smallest native size >= n, or None."""
    return next((s for s in native_sizes() if s >= n), None)


def build(src, N, **defines):
    """Compile cuda/<src> for FFT size N (cached as a .so) and load it.  Raises ValueError if N has no
    split R * M, RuntimeError if the build fails, OSError if there is no nvcc."""
    nat = native_sizes()
    R = next((R for R in range(1, 17) if N % R == 0 and N // R in nat), None)
    if R is None:
        raise ValueError(f"FFT size {N} is not R * M with M native in cuFFTDx (MATHDX_ROOT={_MATHDX})")
    import cupy as cp                         # imported here: importing this module must not touch the GPU
    sm = os.environ.get("CUFFTDX_SM") or cp.cuda.Device().compute_capability
    defines = dict(RADIX=R, FFT_M=N // R, **defines)
    tag = "_".join(f"{k}{v}" for k, v in sorted(defines.items()))
    path = _HERE / src
    so = _SO_DIR / f"lib{path.stem}_sm{sm}_{tag}.so"
    newest = max(path.stat().st_mtime, (_HERE / "fft_lines.cuh").stat().st_mtime)
    if not so.exists() or so.stat().st_mtime < newest:
        logger.info(f"cuFFTDx JIT-compiling {src} {tag} ...")
        tmp = f"{so}.{os.getpid()}.tmp"
        # -fno-gnu-unique: otherwise template statics are shared between such libraries in one process
        cmd = [_NVCC, "-O3", "--std=c++17", f"-arch=sm_{sm}", "-Xcompiler", "-fPIC,-fno-gnu-unique", "-shared",
               f"-I{_MATHDX}/include", f"-I{_MATHDX}/external/cutlass/include", f"-DSM_VER={sm}0",
               *[f"-D{k}={v}" for k, v in defines.items()], str(path), "-o", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{src} build failed ({tag}):\n{r.stderr[-2000:]}")
        os.replace(tmp, so)                   # atomic: MPI ranks may build the same file
    return ctypes.CDLL(str(so))


def call(f, *args):
    """Call a kernel entry point: cupy arrays and None go as pointers, numbers as int; the current stream
    is appended."""
    import cupy as cp
    a = [ctypes.c_void_p(x.data.ptr) if isinstance(x, cp.ndarray) else ctypes.c_void_p(None) if x is None
         else ctypes.c_int(int(x)) for x in args]
    e = f(*a, ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if e:
        raise RuntimeError(f"{f.__name__}: CUDA error {e}")
