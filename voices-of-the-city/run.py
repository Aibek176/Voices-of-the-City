"""Reproduce everything: python run.py"""
import subprocess
import sys

for step in ("stage1", "stage2", "stage3", "train", "drift", "report"):
    print(f"=== {step}", flush=True)
    subprocess.run([sys.executable, "-m", f"src.{step}"], check=True)
