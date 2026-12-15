"""Independent reconstruction of the three mechanisms named in Cui et al.'s abstract.
Layer details here are our choices, not the authors' published implementation.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def conv(cin,cout,k=3,stride=1,act=True):
    units=[nn.Conv2d(cin,cout,k,stride,(k-1)//2,bias=False),nn.BatchNorm2d(cout)]
    if act: units.append(nn.ReLU(inplace=True))
    return nn.Sequential(*units)

class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.branch=nn.Sequential(conv(c,c),conv(c,c,act=False))
    def forward(self,x):
        return F.relu(x+self.branch(x))

class DualSparseECA(nn.Module):
    """Two local channel filters on average and maximum descriptors.
    A finite dead zone gives exact zeros. The residual multiplier keeps gradients alive.
    """
    def __init__(self,width=5):
        super().__init__()
        self.gates=nn.Conv1d(2,2,width,padding=width//2,groups=2,bias=True)
        nn.init.constant_(self.gates.bias,.10)
    def forward(self,avg,peak):
        paths=self.gates(torch.stack((avg,peak),dim=1))
        return F.relu(torch.tanh(paths)).mean(dim=1)

class MDRApprox(nn.Module):
    """Grayscale backbone, three receptive fields, sparse channel gating and instance routing."""
    def __init__(self,classes=11,dim=128):
        super().__init__()
        widths=(32,64,128)
        self.stem=nn.Sequential(conv(1,32,4,4),Residual(32))
        self.middle=nn.Sequential(conv(32,64,3,2),Residual(64))
        self.deep=nn.Sequential(conv(64,128,3,2),Residual(128),Residual(128))
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(c,dim,bias=False),nn.BatchNorm1d(dim)) for c in widths])
        self.attn=nn.ModuleList([DualSparseECA() for _ in widths])
        self.router=nn.Sequential(nn.Linear(sum(widths)+2,48),nn.ReLU(),nn.Linear(48,3))
        self.centers=nn.Parameter(F.normalize(torch.randn(classes,dim)))
    def forward(self,x,attend=True,route=True):
        a=self.stem(x); b=self.middle(a); c=self.deep(b)
        pool=[f.mean((2,3)) for f in (a,b,c)]
        if route:
            # Contrast and roughness are simple image quality cues, not scribe metadata.
            contrast=(x.square().mean((2,3))-x.mean((2,3)).square()).clamp_min(1e-6).sqrt()
            roughness=(x[:,:,:,1:]-x[:,:,:,:-1]).abs().mean((2,3))
            alpha=F.softmax(self.router(torch.cat([*pool,contrast,roughness],1)),dim=1)
        else:
            alpha=x.new_full((len(x),3),1/3)
        codes=[];gates=[]
        for f,m,attention,project in zip((a,b,c),pool,self.attn,self.heads):
            if attend:
                g=attention(m,f.amax((2,3)))
                gates.append(g)
                m=m*(.5+g)
            codes.append(F.normalize(project(m),dim=1))
        z=F.normalize((torch.stack(codes,dim=1)*alpha[:,:,None]).sum(1),dim=1)
        return z,z@F.normalize(self.centers,dim=1).T,alpha,gates

def angular_loss(cos,y,balance,margin=.25,scale=20):
    pos=cos.gather(1,y[:,None]).clamp(-1+1e-6,1-1e-6)
    target=pos*math.cos(margin)-(1-pos.square()).sqrt()*math.sin(margin)
    target=torch.where(pos>math.cos(math.pi-margin),target,pos-margin*math.sin(margin))
    return F.cross_entropy(scale*cos.scatter(1,y[:,None],target),y,weight=balance)
