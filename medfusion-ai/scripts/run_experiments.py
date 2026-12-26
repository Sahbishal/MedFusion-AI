"""Run the same manifest against a small research matrix, preserving independent outputs."""
import argparse, subprocess, sys
from ml.config import LABELS
p=argparse.ArgumentParser();p.add_argument("modality",choices=LABELS);p.add_argument("--epochs",type=int,default=20);p.add_argument("--batch",type=int,default=16);a=p.parse_args()
base=[sys.executable,"-m","ml.train","--modalities",a.modality,"--epochs",str(a.epochs),"--batch",str(a.batch),"--output","experiments"]
for model in ("cnn","resnet50","densenet121","efficientnet_b0"):subprocess.run([*base,"--model",model],check=True)
for variant in ("backbone","multiscale","fusion","full"):subprocess.run([*base,"--model","medfusion","--variant",variant],check=True)
