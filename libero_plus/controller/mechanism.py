import torch
from torch import nn
try:from .nets import conv,Block
except ImportError:from nets import conv,Block
class Mechanism(nn.Module):
 def __init__(self):
  super().__init__()
  self.stem=nn.Sequential(conv(3,16,5,2),conv(16,28,3,2),Block(28),conv(28,40,3,2),Block(40),conv(40,32,3,2),conv(32,12,3,2))
  self.head=nn.Sequential(nn.Linear(384+17,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,2))
 def forward(self,x,c):
  v=self.stem(x.flatten(0,1).float().permute(0,3,1,2)/64.-1.9).reshape(len(x),-1)
  return self.head(torch.cat([v,nn.functional.one_hot(c[:,0].long(),5).float(),c[:,1:]],1)).float()
