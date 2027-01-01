import torch
from torch import nn
try:from .nets import conv
except ImportError:from nets import conv
class Slot(nn.Module):
 def __init__(self):
  super().__init__()
  self.s=nn.Sequential(conv(3,8,5,2),conv(8,12,3,2),conv(12,12,3,2),conv(12,8,3,2),conv(8,2))
  self.fc=nn.Sequential(nn.Linear(140,12),nn.SiLU(),nn.Linear(12,2))
  self.register_buffer('p0',torch.tensor([[-.433,-.15,.322,1.,0.,0.,0.,-1.,0.,0.,0.,-1.]]))
 def forward(self,x,p):
  h=self.s(x.float().permute(0,3,1,2)/64-1.9)
  return self.fc(torch.cat([h.flatten(1),(p-self.p0)*20],1))
