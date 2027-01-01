import torch
from torch import nn
try:from .nets import Block,conv
except ImportError:from nets import Block,conv
scale=[.085,.085,.05,.07,.07,.28]
class Frame(nn.Module):
 def __init__(self):
  super().__init__()
  self.s=nn.Sequential(conv(3,32,5,2),conv(32,48,3,2),Block(48),conv(48,64,3,2),Block(64),conv(64,96,3,2),Block(96),conv(96,96,3,2),Block(96),conv(96,48,1))
  self.state=nn.Sequential(nn.Linear(25,128),nn.SiLU(),nn.Linear(128,128))
  self.head=nn.Sequential(nn.Linear(48*16*3+128,384),nn.BatchNorm1d(384),nn.SiLU(),nn.Linear(384,192),nn.SiLU(),nn.Linear(192,7))
 def forward(self,x,p):
  h=self.s(x.flatten(0,1).float().permute(0,3,1,2)/64.-1.9).reshape(len(x),-1)
  return self.head(torch.cat([h,self.state(p*4)],1)).float()
class Trigger(nn.Module):
 def __init__(self):
  super().__init__()
  self.s=nn.Sequential(conv(3,24,5,2),conv(24,32,3,2),Block(32),conv(32,48,3,2),Block(48),conv(48,64,3,2),Block(64),conv(64,64,3,2),Block(64),conv(64,32,1))
  self.head=nn.Sequential(nn.Linear(32*16*2+13,192),nn.BatchNorm1d(192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,7))
 def forward(self,x,p):
  h=self.s(x.flatten(0,1).float().permute(0,3,1,2)/64.-1.9).reshape(len(x),-1)
  return self.head(torch.cat([h,p*4],1)).float()
