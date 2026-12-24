"""Build the shared library, the CLI and the scalar reference with the local C compiler."""
import os, platform, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__))
CC, win = os.environ.get("CC", "gcc"), sys.platform == "win32"
F = ["-std=gnu11", "-O3", "-Wall", "-Wextra", "-fopenmp", "-static" if win else "-fPIC"]
ARCH = os.environ.get("IOAI_ARCH", "-mcpu=native" if platform.machine() in ("aarch64", "arm64") else "-march=native").split()
LIB = "lib%s" + (".dll" if win else ".so")      # the prefix keeps Python from importing ioai.so instead of ioai.py


def cc(args):
    return subprocess.Popen([CC, *args], cwd=H, stderr=subprocess.PIPE, text=True)


def links(extra):
    open(os.path.join(H, "probe.c"), "w").write("#include <omp.h>\nint main(void){return omp_get_max_threads() < 1;}\n")
    p = cc(F + ["probe.c", "-o", "probe.exe"] + extra); p.communicate()
    for f in ("probe.c", "probe.exe"):
        if os.path.exists(os.path.join(H, f)):
            os.remove(os.path.join(H, f))
    return p.returncode == 0


LD = next((x for x in ([], ["-lgomp", "-ldl"]) if links(x)), []) if win else []     # some MinGW need libdl for a static libgomp
jobs = [("library", F + ARCH + ["-shared", "model.c", "-o", LIB % "ioai"] + LD),
        ("scalar reference", F + ["-DIOAI_SCALAR", "-shared", "model.c", "-o", LIB % "ioai_scalar"] + LD),
        ("command line", F + ARCH + ["model.c", "main.c", "-o", "ioai" + (".exe" if win else "")] + LD),
        # refuses to compile if any floating-point register would be used
        ("no-float check", ["-std=gnu11", "-O2", "-DIOAI_SCALAR", "-mgeneral-regs-only", "-c", "model.c", "-o", "nofloat.o"])]
bad = 0
for (name, _), p in zip(jobs, [cc(j) for _, j in jobs]):
    err = p.communicate()[1]
    if p.returncode or err:
        print(err[-3000:])
    if p.returncode:
        optional = win and name == "no-float check"             # some versions of windows.h need SSE; Linux checks it
        print(name, "skipped" if optional else "FAILED"); bad += not optional
print("build", "FAILED" if bad else "ok"); sys.exit(bool(bad))
