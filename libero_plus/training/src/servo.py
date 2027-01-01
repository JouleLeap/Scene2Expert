import torch
from torch import nn
try:from .nets import Block,conv
except ImportError:
 try:from nets import Block,conv
 except ImportError:from deploy.nets import Block,conv
class Servo(nn.Module):
 def __init__(self):
  super().__init__()
  self.emb=nn.Embedding(24,16)
  self.image=nn.Sequential(conv(3,32,5,2),conv(32,48,3,2),Block(48),conv(48,64,3,2),Block(64))
  self.state=nn.Sequential(nn.Linear(25,64),nn.SiLU(),nn.Linear(64,32))
  self.down=nn.Sequential(conv(96,96),Block(96),conv(96,96,3,2),Block(96),conv(96,32,1))
  self.head=nn.Sequential(nn.Linear(32*64+32,192),nn.BatchNorm1d(192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,4))
 def forward(self,x,p):
  u=self.image(x.float().permute(0,3,1,2)/64.-1.9)
  f=self.state(torch.cat([self.emb(p[:,0].long()),p[:,1:7]*16,p[:,7:]*6],1))
  h=self.down(torch.cat((u,f[:,:,None,None].expand(-1,-1,16,16)),1)).flatten(1)
  return self.head(torch.cat((h,f),1)).float()
