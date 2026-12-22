import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from sklearn.metrics import confusion_matrix, cohen_kappa_score

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False


def first_mat_value(mat):
    return mat[[k for k in mat.keys() if not k.startswith('__')][0]]


def normalize_cube(x):
    x=x.astype(np.float32); lo=x.min(axis=(0,1),keepdims=True); hi=x.max(axis=(0,1),keepdims=True)
    return (x-lo)/(hi-lo+1e-8)


class PatchDataset(Dataset):
    #xiugai
    # Original source: public repos load pre-extracted patches; this dataset extracts aligned HSI+SAR patches from Augsburg/Berlin on the fly.
    def __init__(self,hsi,sar,points,labels,patch):
        self.points=np.asarray(points,dtype=np.int64); self.labels=np.asarray(labels,dtype=np.int64); self.patch=patch
        pad=patch//2
        self.hsi=np.pad(hsi,((pad,pad),(pad,pad),(0,0)),mode='reflect')
        self.sar=np.pad(sar,((pad,pad),(pad,pad),(0,0)),mode='reflect')
    def __len__(self): return len(self.points)
    def __getitem__(self,i):
        r,c=self.points[i]; p=self.patch
        h=self.hsi[r:r+p,c:c+p]; s=self.sar[r:r+p,c:c+p]
        h=torch.from_numpy(np.transpose(h,(2,0,1)).copy()).float()
        s=torch.from_numpy(np.transpose(s,(2,0,1)).copy()).float()
        return h,s,torch.tensor(self.labels[i],dtype=torch.long),torch.tensor(i,dtype=torch.long)


class SARGuidedFusionCNN(nn.Module):
    #xiugai
    # Original baseline simply concatenated HSI and SAR; this variant lets SAR structural responses gate HSI spatial-spectral features for HSI+SAR classification.
    def __init__(self,hsi_bands,sar_channels,num_classes,patch=7,width=48):
        super().__init__()
        self.hsi=nn.Sequential(
            nn.Conv2d(hsi_bands,width,1),nn.BatchNorm2d(width),nn.ReLU(),
            nn.Conv2d(width,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),
        )
        self.sar=nn.Sequential(
            nn.Conv2d(sar_channels,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),
            nn.Conv2d(width,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),
        )
        self.sar_gate=nn.Sequential(nn.Conv2d(width,width,1),nn.Sigmoid())
        self.hsi_gate=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(width,width,1),nn.Sigmoid())
        self.fuse=nn.Sequential(
            nn.Conv2d(width*2,width,1),nn.BatchNorm2d(width),nn.ReLU(),
            nn.Conv2d(width,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head=nn.Linear(width,num_classes); self.hsi_head=nn.Linear(width,num_classes); self.sar_head=nn.Linear(width,num_classes)
    def forward(self,h,s):
        hf=self.hsi(h); sf=self.sar(s)
        hf_guided=hf*(1.0+self.sar_gate(sf))
        sf_guided=sf*(1.0+self.hsi_gate(hf))
        f=self.fuse(torch.cat([hf_guided,sf_guided],1)).flatten(1)
        return self.head(f), self.hsi_head(hf.mean((2,3))), self.sar_head(sf.mean((2,3)))


def logits_only(out): return out[0] if isinstance(out,(tuple,list)) else out


def train_epoch(model,loader,opt,device,aux_weight=0.2):
    model.train(); ce=nn.CrossEntropyLoss(); total=0
    for h,s,y,_ in loader:
        h=h.to(device); s=s.to(device); y=y.to(device); out=model(h,s); logits=logits_only(out)
        loss=ce(logits,y)
        if isinstance(out,(tuple,list)) and len(out)>=3: loss=loss+aux_weight*(ce(out[1],y)+ce(out[2],y))*0.5
        opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()*len(y)
    return total/max(1,len(loader.dataset))


def evaluate(model,loader,device,nc):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for h,s,y,_ in loader:
            pred=logits_only(model(h.to(device),s.to(device))).argmax(1).cpu().numpy(); ps.append(pred); ys.append(y.numpy())
    y=np.concatenate(ys); p=np.concatenate(ps); cm=confusion_matrix(y,p,labels=np.arange(nc))
    per=np.divide(np.diag(cm),cm.sum(1),out=np.zeros(nc,float),where=cm.sum(1)>0)
    return float((y==p).mean()), float(per.mean()), float(cohen_kappa_score(y,p)), cm, per

