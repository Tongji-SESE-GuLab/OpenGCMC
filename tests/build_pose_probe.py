"""Make a private Python package and CPU library with the read-only joint proposal probe."""
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import sys

src = Path(__file__).resolve().parents[1]
destination = Path(sys.argv[1]).resolve()  # directory to place on PYTHONPATH for these tests
if destination == src or src in destination.parents:
    raise ValueError("Place the diagnostic package outside the production source tree")
package = destination / "poremc"
shutil.copytree(src / "poremc", package, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("*.pyc", "__pycache__", "*.so", "*.dylib"))
library = package / ("libporemc.dylib" if sys.platform == "darwin" else "libporemc.so")
native = src / "native"
command = [*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared",
           "-fno-fast-math", "-ffp-contract=off", str(native / "kernels.cpp"),
           str(src / "tests/rigid_pose_probe.cpp"), str(native / "ewald_state.cpp"), str(native / "host_grid.cpp"),
           "-o", str(library)]
if sys.platform.startswith("linux"):
    command.append("-ldl")
subprocess.run(command, check=True)
print(library)
