import torch,numpy as np,sys,glob,os,time
from deploy.nets import Finder,Fuse
from torch.nn import functional as F
def extract(path,model):
 data=np.load(path);y=data['y'];meta=data['meta']
 # independent views of the same scene in groups of 24
 P=meta[:,:3];T=meta[:,3:12].reshape(-1,3,3);ref=meta[:,12:15];truth=meta[:,15:18]
 R=T[:,:,[1,0,2]]*[1,1,-1];P=P+(T@np.array([.05,0,-.097]))
 prior=np.einsum('bij,bi->bj',R,ref-P)
 cond=y[:,:5].copy();cond[:,2:4]=64-prior[:,:2]*83.406/np.minimum(prior[:,2:],-.05);cond[:,4]=-prior[:,2]
 preds=[]
 with torch.inference_mode():
  ims=torch.from_numpy(data['im']).cuda()
  C=torch.tensor(cond,device='cuda')
  for x,z in zip(ims.split(512),C.split(512)):
   with torch.autocast('cuda',dtype=torch.bfloat16):o=model(x,z)
   preds.append(model.decode(o).cpu().numpy())
 v=np.concatenate(preds)
 uv=(v[:,:2]-64)/83.406;ray=(R[:,:,:2]@uv[:,:,None])[:,:,0]-R[:,:,2]
 t=(ref[:,2]-P[:,2])/np.minimum(ray[:,2],-.18)
 delta=P+ray*t[:,None]-ref
 arr=np.c_[y[:,0],delta[:,:2]*10,v[:,2:],ray[:,:2],(P-ref)*4,T[:,0,0],T[:,1,0]]
 target=np.c_[(truth-ref)*10,np.sin(y[:,11]*np.pi/90),np.cos(y[:,11]*np.pi/90)]
 ix=(y[:,1]==0)
 return arr.reshape(-1,24,14),target[::24],ix.reshape(-1,24)
def create(run):
 torch.cuda.set_device(4);torch.manual_seed(921)
 m=Finder().cuda().eval().to(memory_format=torch.channels_last)
 os.makedirs('fusion',exist_ok=True)
 for k in range(4):
  m.load_state_dict(torch.load('runs/'+run+f'/deploy/v{k}.pt',weights_only=True,map_location='cuda'))
  paths=sorted(f for f in glob.glob('data/v5/*.npz') if int(f.split('/')[-1][:2])//10==k)
  vals=[]
  for p in paths:
   vals.append(extract(p,m))
  x,y,w=map(np.concatenate,zip(*vals))
  np.savez(f'fusion/{k}.npz',x=x.astype('float32'),y=y,w=w)
  print('extracted',k,x.shape)
def train(run):
 torch.cuda.set_device(4);torch.manual_seed(1187)
 model=Fuse().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.002)
 data=[np.load(f'fusion/{k}.npz') for k in range(4)]
 X,Y,W=[torch.as_tensor(np.concatenate([d[s] for d in data]),device='cuda',dtype=torch.float32) for s in ('x','y','w')]
 for ep in range(120):
  if ep==95:opt.param_groups[0]['lr']=.0004
  avg=0
  for idx in torch.randperm(len(X),device='cuda').split(512):
   inds=torch.multinomial(W[idx]+1e-8,3,replacement=False)
   x=X[idx[:,None],inds]
   if ep%4==0:x=x[:,0:1].expand(-1,3,-1)
   y=Y[idx];pred=model(x)
   loss=(F.smooth_l1_loss(pred[:,:5],y.clamp(-2.5,2.5),beta=.1,reduction='none')*torch.tensor([2.,2.,2.,.45,.45],device='cuda')).mean()
   loss+=.06*F.binary_cross_entropy_with_logits(pred[:,5],((pred[:,:2].detach()-y[:,:2]).norm(dim=1)<.15).float())
   opt.zero_grad();loss.backward();opt.step()
   avg+=loss.detach()*len(x)
  if ep%10==0:print(ep,avg.item()/len(X))
 torch.save(model.state_dict(),'runs/'+run+'/deploy/fusion.pt')
if __name__=='__main__':create(sys.argv[1]);train(sys.argv[1])
