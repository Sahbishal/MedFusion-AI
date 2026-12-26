"""Train, calibrate, and evaluate on held-out partitions. Run from repo root."""
import argparse, json, math, random, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
from .model import build
from .data import MedicalDataset
from .config import LABELS, DISPLAY, ROOT

def collect(model,loaders,device):
    model.eval(); out={}
    with torch.no_grad():
        for m,loader in loaders.items():
            logits,ys=[],[]
            for x,y in loader:
                logits.append(model(x.to(device),m).cpu());ys.append(y)
            out[m]=(torch.cat(logits),torch.cat(ys))
    return out

def get_temp(logits,y):
    log_t=torch.zeros((),requires_grad=True); opt=torch.optim.LBFGS([log_t],lr=.1,max_iter=50)
    def closure():
        opt.zero_grad(); loss=nn.functional.cross_entropy(logits/log_t.exp().clamp(.05,20),y);loss.backward();return loss
    opt.step(closure);return float(log_t.detach().exp().clamp(.05,20))

def evaluate(logits,y,temp):
    p=(logits/temp).softmax(1).numpy();y=y.numpy();pred=p.argmax(1); num=p.shape[1]
    precision,recall,f1,_=precision_recall_fscore_support(y,pred,labels=list(range(num)),average=None,zero_division=0)
    cm=confusion_matrix(y,pred,labels=list(range(num))); specific=[]
    for i in range(num):
        fp=cm[:,i].sum()-cm[i,i]; tn=cm.sum()-cm[i,:].sum()-fp;specific.append(float(tn/max(tn+fp,1)))
    conf=p.max(1);correct=pred==y
    ece=0.
    for l in np.linspace(0,0.9,10):
        sel=(conf>=l)&(conf<(l+.1 if l<.899 else 1.001))
        if sel.any():ece+=sel.mean()*abs(conf[sel].mean()-correct[sel].mean())
    auc=None
    try: auc=float(roc_auc_score(y,p[:,1]) if num==2 else roc_auc_score(y,p,multi_class="ovr",average="macro",labels=list(range(num))))
    except ValueError: pass
    return {"n":len(y),"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro",labels=list(range(num)),zero_division=0)),"precision":float(precision.mean()),"recall":float(recall.mean()),"specificity":float(np.mean(specific)),"roc_auc":auc,"ece":float(ece),"brier":float(np.mean(((p-np.eye(num)[y])**2).sum(1))),"confusion_matrix":cm.tolist(),"per_class_f1":f1.tolist()}

def threshold(logits,y,temp):
    p=(logits/temp).softmax(1); c,i=p.max(1)
    # Conservative validation criterion: minimum 10 accepted and at least 90% selective accuracy.
    for t in [.5,.6,.7,.8,.85,.9,.95,.98,.99]:
        s=c>=t
        if int(s.sum())>=10 and float((i[s]==y[s]).float().mean())>=.9:return t
    return 1.01

def run(a):
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if a.model!="medfusion" and len(a.modalities)!=1:raise ValueError("Baselines support one modality per run")
    device=torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    sets={s:{m:MedicalDataset(Path(a.manifests)/(m+".csv"),s) for m in a.modalities} for s in ["train","val","test"]}
    for s,items in sets.items():
        for m,ds in items.items():
            if not len(ds):raise ValueError(f"Empty {s} split for {m}")
            if {r["label"] for r in ds.rows}!=set(LABELS[m]): print(f"Warning: {m} {s} does not contain every class")
    loaders={s:{m:DataLoader(d,batch_size=a.batch,shuffle=s=="train",num_workers=0) for m,d in items.items()} for s,items in sets.items()}
    model=build(a.model,a.modalities[0],a.pretrained,a.variant).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",patience=2)
    loss_fn={}
    for m,d in sets["train"].items():
        counts=np.bincount([LABELS[m].index(r["label"]) for r in d.rows],minlength=len(LABELS[m]))
        if (counts==0).any():raise ValueError("Training split misses a class: "+m)
        w=counts.sum()/(len(counts)*counts);loss_fn[m]=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=device))
    best=-1;state=None;history=[];bad=0
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    for ep in range(a.epochs):
        model.train();iters={m:iter(l) for m,l in loaders["train"].items()};total=0;steps=0
        for _ in range(max(len(l) for l in loaders["train"].values())):
            for m,l in loaders["train"].items():
                try:x,y=next(iters[m])
                except StopIteration:iters[m]=iter(l);x,y=next(iters[m])
                opt.zero_grad();x=x.to(device);y=y.to(device)
                with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
                    loss=loss_fn[m](model(x,m),y)
                scaler.scale(loss).backward();scaler.step(opt);scaler.update();total+=float(loss.detach());steps+=1
        val=collect(model,loaders["val"],device);val_f1=float(np.mean([evaluate(z,y,1)["macro_f1"] for z,y in val.values()]));val_loss=float(np.mean([nn.functional.cross_entropy(z,y).item() for z,y in val.values()]))
        history.append({"epoch":ep+1,"train_loss":total/steps,"val_loss":val_loss,"val_macro_f1":val_f1});print(history[-1]);sched.step(val_f1)
        if val_f1>best:best=val_f1;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0
        else:bad+=1
        if bad>=a.patience:break
    model.load_state_dict(state);val=collect(model,loaders["val"],device);test=collect(model,loaders["test"],device)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    for m,(z,y) in val.items():
        t=get_temp(z,y);th=threshold(z,y,t);metrics=evaluate(*test[m],t);test_probs=(test[m][0]/t).softmax(1);keep=test_probs.max(1).values>=th
        metrics["coverage"]=float(keep.float().mean());metrics["selective_accuracy"]=float((test_probs.argmax(1)[keep]==test[m][1][keep]).float().mean()) if keep.any() else None
        meta={"architecture":a.model,"variant":a.variant,"modality":m,"labels":LABELS[m],"temperature":t,"threshold":th,"seed":a.seed,"metrics":metrics,"history":history,"parameters":sum(p.numel() for p in model.parameters()),"manifest_sha256":hashlib.sha256((Path(a.manifests)/(m+".csv")).read_bytes()).hexdigest()}
        stem=f"{a.model}-{a.variant}-{m}";torch.save(state,out/(stem+".pth"));(out/(stem+".json")).write_text(json.dumps(meta,indent=2));print(stem,metrics)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--modalities",nargs="+",choices=LABELS,required=True);p.add_argument("--model",choices=["medfusion","cnn","resnet50","densenet121","efficientnet_b0"],default="medfusion");p.add_argument("--variant",choices=["full","backbone","multiscale","fusion"],default="full");p.add_argument("--manifests",default=str(ROOT/"data/processed"));p.add_argument("--output",default=str(ROOT/"checkpoints"));p.add_argument("--epochs",type=int,default=20);p.add_argument("--batch",type=int,default=16);p.add_argument("--lr",type=float,default=.0003);p.add_argument("--patience",type=int,default=5);p.add_argument("--seed",type=int,default=42);p.add_argument("--cpu",action="store_true");p.add_argument("--pretrained",action="store_true");run(p.parse_args())
