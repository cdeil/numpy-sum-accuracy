"""Build the NumPy branch in the submodule, and run programs or tests with it.

    python prototype/branch.py build
    python prototype/branch.py test numpy._core.tests.test_precise_sum
    python prototype/branch.py run my_script.py

Build and installation go to $NUMPY_SUM_ACCURACY_DATA, by default ~/data/numpy-sum-accuracy.
The first build takes about a minute, later ones a few seconds.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

NUMPY = Path(__file__).resolve().parents[1] / "numpy"
DATA = Path(os.environ.get("NUMPY_SUM_ACCURACY_DATA", Path.home() / "data/numpy-sum-accuracy"))
BUILD, INSTALL = DATA / "build", DATA / "install"


def build():
    meson = [sys.executable, "vendored-meson/meson/meson.py"]
    DATA.mkdir(parents=True, exist_ok=True)
    if not (BUILD / "build.ninja").exists():
        command = [*meson, "setup", BUILD, f"--prefix={INSTALL}", "-Dbuildtype=release", "-Db_ndebug=if-release"]
        subprocess.run(command, cwd=NUMPY, check=True, stdout=subprocess.DEVNULL)
    log = DATA / "build.log"
    with log.open("w") as f:
        done = subprocess.run(["ninja", "-C", BUILD], cwd=NUMPY, stdout=f, stderr=subprocess.STDOUT)
    if done.returncode:
        sys.exit("".join(log.read_text(errors="replace").splitlines(keepends=True)[-60:]))
    subprocess.run([*meson, "install", "-C", BUILD, "--quiet"], cwd=NUMPY, check=True, stdout=subprocess.DEVNULL)
    run(["-c", "import numpy; print('built NumPy', numpy.__version__, 'with', numpy.precise_sum)"])


def run(arguments, **kwargs):
    site = next(p.parent for p in INSTALL.glob("**/site-packages/numpy"))
    environment = {**os.environ, "PYTHONPATH": str(site)}
    code = subprocess.run([sys.executable, *arguments], env=environment, **kwargs).returncode
    if code:
        sys.exit(code)


if __name__ == "__main__":
    action, *arguments = sys.argv[1:] or ["help"]
    if action == "build":
        build()
    elif action == "test":  # not from the source folder, which has no compiled modules
        files = DATA / "test-files"  # all tests of NumPy write several GB, too much for some /tmp
        try:
            run(["-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={files}", "--pyargs", *arguments], cwd=DATA)
        finally:
            shutil.rmtree(files, ignore_errors=True)
    elif action == "run":
        run(arguments)
    else:
        sys.exit(__doc__)
