"""Windows-only detached bootstrap; run with an existing CUDA-enabled Python.

Own code/config archive is copied from the Mac; third-party code and weights
are fetched on this compute machine, never on the Mac.
"""
import os
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path("E:/AI/solar-dinomaly-1130")
PROJECT = Path("C:/Users/user/agent-workspace/projects/aicup-solar")
SHA = "1f252be03a918789b19848f0ca37166e7c28dada"
os.environ["PATH"] = "C:/Program Files/Git/cmd;" + os.environ["PATH"]
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONUNBUFFERED"] = "1"
ROOT.mkdir(parents=True, exist_ok=True)
with tarfile.open(ROOT / "transfer.tgz") as archive:
    archive.extractall(ROOT, filter="data")
if not (ROOT / "env/Scripts/python.exe").exists():
    subprocess.run([sys.executable,"-m","venv","--system-site-packages",str(ROOT/"env")],check=True)
# A nested venv does not inherit its parent's CUDA packages automatically.
# An isolated .pth reuses them without modifying the existing vision environment.
(ROOT / "env/Lib/site-packages/solar_cuda_base.pth").write_text(
    str(Path(sys.executable).parents[1] / "Lib/site-packages") + "\n")
python = str(ROOT / "env/Scripts/python.exe")
subprocess.run([python,"-m","ensurepip","--upgrade"],check=True)
subprocess.run([python,"-m","pip","install","--disable-pip-version-check","--retries","3",
                "--timeout","60","timm==0.9.12","scikit-image","scikit-learn","pandas",
                "scipy","matplotlib","ptflops","opencv-python-headless","shapely","einops",
                "tabulate==0.9.0"],check=True)
if not (ROOT / "upstream/.git").exists():
    subprocess.run(["git","clone","https://github.com/guojiajeremy/Dinomaly.git",str(ROOT/"upstream")],check=True)
subprocess.run(["git","-C",str(ROOT/"upstream"),"checkout","--detach",SHA],check=True)
os.chdir(ROOT / "upstream")
subprocess.run([python,str(ROOT/"code/run.py"),"--project",str(PROJECT),
    "--upstream",str(ROOT/"upstream"),"--splits",str(ROOT/"code/splits"),
    "--official-groups",str(ROOT/"code/train_groups.csv"),
    "--out",str(ROOT/"smoke-official"),"--folds","0","--steps","5","--size","224",
    "--batch","4","--max-fit","64","--max-calibration","16","--smoke-eval","8"],check=True)
print("DESKTOP_DINOMALY_SMOKE_DONE",flush=True)
