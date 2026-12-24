"""Build the shared library, the CLI and the scalar reference with the local C compiler."""
import os, platform, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__))
CC, win = os.environ.get("CC", "gcc"), sys.platform == "win32"
F = ["-std=gnu11", "-O3", "-Wall", "-Wextra", "-fopenmp", "-static" if win else "-fPIC"]
ARCH = os.environ.get("IOAI_ARCH", "-mcpu=native" if platform.machine() in ("aarch64", "arm64") else "-march=native").split()
so = ".dll" if win else ".so"
LD = ["-lgomp", "-ldl"] if win else []          # static libgomp on MinGW needs it
jobs = [F + ARCH + ["-shared", "model.c", "-o", "ioai" + so] + LD,
        F + ["-DIOAI_SCALAR", "-shared", "model.c", "-o", "ioai_scalar" + so] + LD,
        F + ARCH + ["model.c", "main.c", "-o", "ioai" + (".exe" if win else "")] + LD,
        # refuses to compile if any floating-point register would be used
        ["-std=gnu11", "-O2", "-DIOAI_SCALAR", "-mgeneral-regs-only", "-c", "model.c", "-o", "nofloat.o"]]
rc = [p.wait() for p in [subprocess.Popen([CC, *j], cwd=H) for j in jobs]]
print("build", "ok" if not any(rc) else f"FAILED {rc}"); sys.exit(any(rc))
