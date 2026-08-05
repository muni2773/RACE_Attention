"""Build/load the CPU RACE kernels (OpenMP), Linux + macOS.

Two independent extensions, each JIT-compiled once and cached:

  race_pref   -- RACE causal prefix-mean building block
      race_prefix_mean_flat(probsK[NS,T], V[NS,T,D], eps)        -> E[NS,T,D]
      race_prefix_mean_flat_bw(probsK, V, gradE, eps)            -> [gW, gV]

  linear_pref -- Katharopoulos causal linear attention (fast-transformers)
      causal_dot_product(Q,K,V,out)                              # [N,H,L,E/M]
      causal_dot_backward(Q,K,V,grad_out,gQ,gK,gV)

Use lazily:
    from race_ext import load_race, load_linear
    race = load_race(); linear = load_linear()
"""
import os
import platform
from torch.utils.cpp_extension import load

_HERE = os.path.dirname(os.path.abspath(__file__))


def _omp_flags():
    cflags = ["-O3"]
    ldflags = []
    if platform.system() == "Darwin":
        omp = os.environ.get("LIBOMP_PREFIX")
        if not omp:
            for p in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
                if os.path.isdir(p):
                    omp = p
                    break
        if not omp:
            raise SystemExit("libomp not found. `brew install libomp` or set LIBOMP_PREFIX")
        # Header-only from Homebrew's libomp (for the `#pragma omp` the
        # preprocessor needs) -- deliberately NOT linking Homebrew's
        # lib/libomp.dylib. torch itself bundles and loads its own
        # libomp.dylib (ATen's CPU parallel backend is OpenMP), so linking a
        # second, distinct libomp binary puts two independent OpenMP
        # runtimes in one process. That's flagged at load time ("OMP: Error
        # #15: ... already initialized") and setting KMP_DUPLICATE_LIB_OK=1
        # to push past the warning doesn't make it safe: two runtimes
        # racing over the same core/thread-affinity state segfaults on
        # first use here (torch 2.12 / macOS arm64), reproduced with the
        # unmodified kernel before this fix.
        #
        # torch.utils.cpp_extension.load() already links Python extension
        # modules with `-undefined dynamic_lookup` (standard for CPython
        # bundles on macOS), so leaving libomp unlinked here lets the
        # OpenMP symbols resolve lazily, at import time, against the single
        # libomp torch already loaded -- one shared runtime, no duplicate.
        cflags += ["-Xpreprocessor", "-fopenmp", f"-I{omp}/include"]
    else:
        cflags += ["-fopenmp"]
        ldflags += ["-fopenmp"]
    return cflags, ldflags


_race = None
_linear = None


def load_race(verbose=False):
    global _race
    if _race is None:
        cf, lf = _omp_flags()
        _race = load(name="race_pref_cpu",
                     sources=[os.path.join(_HERE, "race_pref.cpp")],
                     extra_cflags=cf, extra_ldflags=lf, verbose=verbose)
    return _race


def load_linear(verbose=False):
    global _linear
    if _linear is None:
        cf, lf = _omp_flags()
        _linear = load(name="linear_pref_cpu",
                       sources=[os.path.join(_HERE, "linear_pref.cpp")],
                       extra_cflags=cf, extra_ldflags=lf, verbose=verbose)
    return _linear


if __name__ == "__main__":
    print("building race_pref ...")
    load_race(verbose=True)
    print("building linear_pref ...")
    load_linear(verbose=True)
    print("OK: both CPU extensions built.")
