import json
from pathlib import Path
from PIL import Image
import numpy as np
from .config import LABELS,DISPLAY

class ModelUnavailable(Exception): pass

def inventory(directory):
    directory=Path(directory);out={}
    for modality in LABELS:
        p=directory/f"medfusion-full-{modality}.json"
        info={"available":False,"modality":modality,"classes":DISPLAY[modality]}
        if p.exists() and p.with_suffix(".pth").exists():
            try:
                m=json.loads(p.read_text())
                if m["modality"]==modality and m["labels"]==LABELS[modality] and m["temperature"]>0 and "metrics" in m:
                    info.update(available=True,version=p.stem,metrics=m["metrics"],history=m.get("history",[]),parameters=m.get("parameters"))
            except (ValueError,KeyError,TypeError):pass
        out[modality]=info
    return out

_cache={}
def predict(image,modality,directory):
    import torch
    import torch.nn.functional as F
    from .model import build
    from .data import transforms
    path=Path(directory)/f"medfusion-full-{modality}.json"
    if not inventory(directory)[modality]["available"]:raise ModelUnavailable("No evaluated checkpoint for this modality.")
    meta=json.loads(path.read_text()); checkpoint=path.with_suffix(".pth")
    key=(str(checkpoint),checkpoint.stat().st_mtime_ns)
    if key not in _cache:
        model=build(meta["architecture"],modality,variant=meta["variant"])
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True));model.eval()
        _cache.clear() if len(_cache)>8 else None;_cache[key]=model
    model=_cache[key];x=transforms()(image.convert("RGB")).unsqueeze(0).requires_grad_(True)
    features=[]
    target=model.explanation_layer
    hook=target.register_forward_hook(lambda module,args,out:features.append(out))
    try:
        logits=model(x,modality);probs=(logits/float(meta["temperature"])).softmax(1)[0];idx=int(probs.argmax())
        grads=torch.autograd.grad(logits[0,idx],features[0])[0]
        cam=(features[0]*grads.mean((2,3),keepdim=True)).sum(1).relu()
        cam=F.interpolate(cam[:,None],size=(image.height,image.width),mode="bilinear",align_corners=False)[0,0].detach().numpy()
        cam=cam/(cam.max()+1e-8)
        heat=np.stack([np.clip(2*cam,0,1),np.clip(2*cam-.4,0,1),np.clip(1-2*cam,0,1)],2)
        original=np.array(image.convert("RGB"))/255.;overlay=Image.fromarray(np.uint8(np.clip(.58*original+.42*heat,0,1)*255))
        confidence=float(probs[idx]);scores=[{"label":label,"score":float(v)} for label,v in zip(DISPLAY[modality],probs.detach())]
        return {"status":"uncertain" if confidence<float(meta["threshold"]) else "completed","prediction":DISPLAY[modality][idx] if confidence>=float(meta["threshold"]) else None,"confidence":confidence,"scores":scores,"model_version":path.stem},overlay
    finally:hook.remove()
