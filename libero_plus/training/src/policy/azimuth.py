import torch
from torch import nn
try:from .nets import Block,conv
except ImportError:from nets import Block,conv
class Azimuth(nn.Module):
 def __init__(self):
  super().__init__()
  self.stem=nn.Sequential(conv(3,32,5,2),conv(32,48,3,2),Block(48))
  self.emb=nn.Embedding(24,12)
  self.conv=nn.Sequential(conv(64,64),Block(64),conv(64,72,3,2),Block(72),conv(72,96,3,2),Block(96),conv(96,48,1))
  self.fc=nn.Sequential(nn.Linear(48*4+13,192),nn.SiLU(),nn.Linear(192,6))
  g=torch.arange(32)*4+2.
  self.register_buffer('grid',torch.stack(torch.meshgrid(g,g,indexing='xy'))[None])
 def forward(self,x,p):
  x=self.stem(x.float().permute(0,3,1,2)/64.-1.9)
  ident=torch.cat([self.emb(p[:,0].long()),p[:,3:4]*3],1)
  diff=(self.grid-p[:,1:3,None,None])/16.
  mask=(-diff.square().sum(1,keepdim=True)).exp()
  h=self.conv(torch.cat([x,ident[:,:,None,None].expand(-1,-1,32,32),diff.clamp(-4,4),mask],1))
  return self.fc(torch.cat([nn.functional.adaptive_avg_pool2d(h,2).flatten(1),ident],1)).float()
