import torch
from torch import nn
import torch.nn.functional as F
def conv(x,y,k=3,s=1):
 return nn.Sequential(nn.Conv2d(x,y,k,s,(k-1)//2,bias=False),nn.BatchNorm2d(y),nn.SiLU())
class Block(nn.Module):
 def __init__(self,c):
  super().__init__();self.layers=nn.Sequential(conv(c,c),nn.Conv2d(c,c,3,1,1,bias=False),nn.BatchNorm2d(c))
 def forward(self,x):return F.silu(x+self.layers(x))
class Finder(nn.Module):
 def __init__(self):
  super().__init__()
  self.stem=nn.Sequential(conv(3,32,5,2),conv(32,48,3,2),Block(48))
  self.emb=nn.Embedding(24,11)
  self.l1=nn.Sequential(conv(64,64),Block(64))
  self.l2=nn.Sequential(conv(64,96,3,2),Block(96),Block(96))
  self.l3=nn.Sequential(conv(96,128,3,2),Block(128),conv(128,64,1))
  self.head=nn.Sequential(conv(224,64),Block(64),nn.Conv2d(64,7,1))
  grid=torch.arange(32)*4+2.
  self.register_buffer('grid',torch.stack(torch.meshgrid(grid,grid,indexing='xy'))[None])
 def forward(self,x,cond):
  y=self.stem(x.float().permute(0,3,1,2)*(1/64.)-1.9)
  emb=self.emb(cond[:,0].long())
  d=(self.grid-cond[:,2:4,None,None])/24.
  z=torch.cat((emb,cond[:,1:2],cond[:,4:5]*2),1)[:,:,None,None]
  h=torch.cat((d.clamp(-4,4),torch.exp(-d.square().sum(1,keepdim=True)),z.expand(-1,-1,32,32)),1)
  a=self.l1(torch.cat([y,h.to(y.dtype)],1))
  b=self.l2(a);c=self.l3(b)
  return self.head(torch.cat([a,F.interpolate(b,scale_factor=2),F.interpolate(c,scale_factor=4)],1)).float()
 def loss(self,out,y):
  d=(y[:,5:7,None,None]-self.grid)*.25
  tgt=torch.softmax((-d.square().sum(1)*1.6).flatten(1),dim=1)
  hm=-(F.log_softmax(out[:,0].flatten(1),dim=1)*tgt).sum(1)
  z=(y[:,10:11]/.025).clamp(-3,3)
  yaw=y[:,11:12]*.03490659
  local=torch.cat([d,z[:,:,None,None].expand(-1,-1,32,32),torch.sin(yaw)[:,:,None,None].expand(-1,-1,32,32),torch.cos(yaw)[:,:,None,None].expand(-1,-1,32,32)],1)
  cost=F.smooth_l1_loss(out[:,1:6],local,reduction='none',beta=.3).flatten(2)
  valid=(y[:,5:7]-64).abs().amax(1)<63
  error=F.binary_cross_entropy_with_logits(out[:,6].mean((1,2)),valid.float())
  loss=hm+(cost*tgt[:,None]).sum((1,2))*.6
  return (loss*valid.float()).mean()+.1*error
 def decode(self,o):
  w=torch.softmax(o[:,0].flatten(1)*1.25,dim=1)
  xy=self.grid+4*o[:,1:3]
  idx=w.argmax(1);near=((self.grid.flatten(2)-self.grid.flatten(2)[0,:,idx].T[:,:,None]).abs().amax(1)<10).float()
  w=w*near;s=w.sum(1,keepdim=True)
  vals=torch.cat([xy,o[:,3:6]],1)
  y=(vals.flatten(2)*w[:,None]).sum(-1)/(s+1e-7)
  return torch.cat([y,s],1)
class Judge(nn.Module):
 def __init__(self):
  super().__init__();self.head=nn.Sequential(nn.Linear(24+12,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
 def forward(self,x):return self.head(x).squeeze(-1)
class Fuse(nn.Module):
 def __init__(self):
  super().__init__()
  self.embed=nn.Embedding(24,12)
  self.feat=nn.Sequential(nn.Linear(12+13,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,64))
  self.reduce=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,6))
 def forward(self,x):
  z=self.feat(torch.cat([self.embed(x[:,:,0].long()),x[:,:,1:].clamp(-5,5)],-1))
  return self.reduce(torch.cat([z.mean(1),z.amax(1)],-1))
