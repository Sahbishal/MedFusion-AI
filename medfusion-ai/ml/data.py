"""Create a manifest using dataset folder layouts or explicit group-aware CSV metadata."""
import csv, hashlib, random, argparse
from pathlib import Path
from PIL import Image
from collections import defaultdict
from .config import ROOT,LABELS,SIZE

def scan(root, modality):
    root=Path(root); rows=[]
    if modality in ("retina","dermoscopy"):
        csv_path=root/("train.csv" if modality=="retina" else "HAM10000_metadata.csv")
        idx={p.stem:p for p in root.rglob("*") if p.suffix.lower() in (".jpg",".jpeg",".png")}
        with csv_path.open(newline="") as f:
            for r in csv.DictReader(f):
                image_id=r["id_code"] if modality=="retina" else r["image_id"]
                label=r["diagnosis"] if modality=="retina" else r["dx"]
                if image_id not in idx: raise ValueError("Missing image "+image_id)
                rows.append((idx[image_id],label,r.get("patient_id") or r.get("lesion_id") or image_id,""))
    else:
        for p in root.rglob("*"):
            if p.suffix.lower() not in (".jpg",".jpeg",".png"): continue
            labels={c.lower():c for c in LABELS[modality]}
            label=next((labels[x.lower()] for x in reversed(p.parts) if x.lower() in labels),None)
            if label is None: continue
            # Keep source-provided test sets untouched. Pneumonia filenames often include person IDs.
            source="test" if any(x.lower() in ("test","testing") for x in p.parts) else ""
            group=p.stem.split("_")[0] if modality=="chest_xray" and p.stem.lower().startswith("person") else p.stem
            rows.append((p,label,group,source))
    return rows

def prepare(root, modality, output, seed=42):
    records=scan(root,modality); seen={}; groups=defaultdict(list); rejected=[]
    for p,label,group,source in records:
        if label not in LABELS[modality]: raise ValueError("Unexpected label "+label)
        try:
            with Image.open(p) as im:
                im.load(); pixel=hashlib.sha256(im.convert("RGB").tobytes()+str(im.size).encode()).hexdigest()
        except Exception: rejected.append(str(p)); continue
        if pixel in seen:
            old=seen[pixel]
            if old[1]!=label: raise ValueError("Conflicting duplicate labels")
            if source=="test" and old[3]!="test":
                groups[old[2]].remove(old); seen[pixel]=(p,label,group,source); groups[group].append(seen[pixel])
            continue
        seen[pixel]=(p,label,group,source); groups[group].append(seen[pixel])
    if not seen: raise ValueError("No usable images found")
    # Reserve entire groups if any member belongs to a source test partition.
    official=any(r[3]=="test" for r in seen.values())
    rng=random.Random(seed); grouped=defaultdict(list); partitions={}
    for group,items in groups.items():
        if not items: continue
        if any(r[3]=="test" for r in items): partitions[group]="test"
        else: grouped[items[0][1]].append(group)
    for label,keys in grouped.items():
        rng.shuffle(keys); n=len(keys); val=max(1,round(n*.15)) if n>=3 else 0; test=max(1,round(n*.15)) if n>=4 and not official else 0
        for i,k in enumerate(keys): partitions[k]="val" if i<val else "test" if i<val+test else "train"
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["path","modality","label","group","split","sha256"])
        for digest,(p,label,group,source) in seen.items(): w.writerow([str(p.resolve()),modality,label,group,partitions[group],digest])
    print(f"{modality}: {len(seen)} unique images; {len(rejected)} corrupt; manifest {output}")
    if not official: print("No official test partition found. Verify group IDs and patient-level independence before using results.")
    return output

def transforms(train=False):
    from torchvision import transforms as T
    layers=[T.Resize((SIZE,SIZE))]
    if train: layers.extend([T.RandomRotation(7),T.ColorJitter(brightness=.1,contrast=.1)])
    layers.extend([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    return T.Compose(layers)

class MedicalDataset:
    def __init__(self, manifest, split):
        with open(manifest,newline="") as f: self.rows=[r for r in csv.DictReader(f) if r["split"]==split]
        self.tf=transforms(split=="train")
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r["path"]) as im: x=self.tf(im.convert("RGB"))
        return x,LABELS[r["modality"]].index(r["label"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("modality",choices=LABELS);p.add_argument("root");p.add_argument("--output");a=p.parse_args()
    prepare(a.root,a.modality,a.output or ROOT/"data"/"processed"/(a.modality+".csv"))
