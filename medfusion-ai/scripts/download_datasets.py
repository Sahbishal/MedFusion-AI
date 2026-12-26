"""Optional Kaggle CLI; requires separately installed kaggle and configured credentials."""
import argparse, subprocess
from pathlib import Path
SOURCES={"brain_mri":"masoudnickparvar/brain-tumor-mri-dataset","chest_xray":"paultimothymooney/chest-xray-pneumonia","dermoscopy":"kmader/skin-cancer-mnist-ham10000"}
p=argparse.ArgumentParser();p.add_argument("modality",choices=[*SOURCES,"retina"]);a=p.parse_args()
target=Path("data/raw")/a.modality;target.mkdir(parents=True,exist_ok=True)
if a.modality=="retina":raise SystemExit("Accept APTOS competition rules and download its labeled training images and train.csv manually: https://www.kaggle.com/competitions/aptos2019-blindness-detection/data")
subprocess.run(["kaggle","datasets","download","-d",SOURCES[a.modality],"-p",str(target),"--unzip"],check=True)
