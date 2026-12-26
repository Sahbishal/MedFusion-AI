"""Experimental multi-task model; no claim of novel or validated performance."""
import torch
from torch import nn
import torch.nn.functional as F
from .config import LABELS

def conv(a,b,k=3,stride=1,dilation=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,padding=dilation*(k//2),dilation=dilation,bias=False),
                         nn.GroupNorm(8,b),nn.SiLU())

class MedFusionNet(nn.Module):
    def __init__(self, fusion=True, attention=True, multiscale=True):
        super().__init__()
        self.fusion, self.use_attention, self.multiscale = fusion, attention, multiscale
        self.adapters = nn.ModuleDict({m:conv(3,32,3,2) for m in LABELS})
        self.backbone = nn.Sequential(conv(32,64,3,2),conv(64,96,3,2),conv(96,128,3,2))
        self.branches = nn.ModuleList([conv(128,128,dilation=d) for d in (1,2,4)])
        self.modality = nn.Embedding(len(LABELS),16)
        self.gate = nn.Sequential(nn.Linear(128*3+16,64),nn.SiLU(),nn.Linear(64,3))
        self.channel = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(128,32,1),nn.SiLU(),nn.Conv2d(32,128,1),nn.Sigmoid())
        self.spatial = nn.Sequential(nn.Conv2d(2,1,7,padding=3),nn.Sigmoid())
        self.explanation_layer = nn.Identity()
        self.heads = nn.ModuleDict({m:nn.Sequential(nn.Dropout(.25),nn.Linear(128,len(c))) for m,c in LABELS.items()})
    def forward(self,x,modality):
        z=self.backbone(self.adapters[modality](x))
        fs=[branch(z) for branch in self.branches] if self.multiscale else [z]*3
        pooled=torch.cat([f.mean((2,3)) for f in fs],1)
        mid=torch.full((x.shape[0],),list(LABELS).index(modality),device=x.device,dtype=torch.long)
        w=self.gate(torch.cat([pooled,self.modality(mid)],1)).softmax(1) if self.fusion else torch.full((x.shape[0],3),1/3,device=x.device)
        z=sum(f*w[:,i,None,None,None] for i,f in enumerate(fs))
        if self.use_attention:
            z=z*self.channel(z); z=z*self.spatial(torch.cat([z.mean(1,keepdim=True),z.amax(1,keepdim=True)],1))
        z=self.explanation_layer(z)
        return self.heads[modality](z.mean((2,3)))

class Baseline(nn.Module):
    def __init__(self, name, modality, pretrained=False):
        super().__init__()
        from torchvision import models
        n=len(LABELS[modality]); weights="DEFAULT" if pretrained else None
        if name=="cnn":
            self.encoder=nn.Sequential(conv(3,32,stride=2),conv(32,64,stride=2),conv(64,128,stride=2))
            self.classifier=nn.Linear(128,n); self.target=self.encoder[-1]
        elif name=="resnet50":
            m=models.resnet50(weights=weights); self.encoder=nn.Sequential(*list(m.children())[:-2]); self.classifier=nn.Linear(2048,n);self.target=self.encoder[-1]
        elif name=="densenet121":
            m=models.densenet121(weights=weights); self.encoder=m.features; self.classifier=nn.Linear(1024,n); self.target=self.encoder[-1]
        elif name=="efficientnet_b0":
            m=models.efficientnet_b0(weights=weights); self.encoder=m.features;self.classifier=nn.Linear(1280,n);self.target=self.encoder[-1]
        else: raise ValueError(name)
    def forward(self,x,modality=None):
        return self.classifier(self.encoder(x).relu().mean((2,3)))

def build(name, modality, pretrained=False, variant="full"):
    if name=="medfusion":
        return MedFusionNet(fusion=variant not in ("backbone","multiscale"), attention=variant=="full", multiscale=variant!="backbone")
    return Baseline(name,modality,pretrained)
