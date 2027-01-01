import torch,glob,os,time,numpy as np
from torch.nn import functional as F
from deploy.mechanism import Mechanism
device='cuda:7';torch.cuda.set_device(7);torch.manual_seed(419)
net=Mechanism().to(device,memory_format=torch.channels_last)
print('size',sum(p.numel() for p in net.parameters()))
assert sum(p.numel() for p in net.parameters())+9891517<=10000000
opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
out='runs/link';os.makedirs(out,exist_ok=True)
epoch0=0
if os.path.exists(out+'/resume.pt'):
 ck=torch.load(out+'/resume.pt',weights_only=True);net.load_state_dict(ck['state']);opt.load_state_dict(ck['optim']);epoch0=ck['epoch']+1
cache={};start=time.time()
for ep in range(epoch0,36):
 while True:
  paths=sorted(f for f in glob.glob('data/link/*.npz') if '.tmp.' not in f)
  if len(paths)>=min(336,144+ep*14):break
  time.sleep(9)
 for path in paths:
  if path in cache:continue
  d=np.load(path)
  cache[path]=[torch.tensor(d[f],device=device) for f in ('im','cond','y')]
 for g in opt.param_groups:g['lr']=.0019*(1+np.cos(np.pi*ep/36))/2+.00005
 avg=0.;n=0;order=np.random.default_rng(ep).permutation(len(paths))
 for j in range(0,len(paths),24):
  X,C,Y=[torch.cat(g) for g in zip(*(cache[paths[u]] for u in order[j:j+24]))]
  for ind in torch.randperm(len(X),device=device).split(384):
   with torch.autocast('cuda',dtype=torch.bfloat16):v=net(X[ind],C[ind])
   err=v[:,0]-Y[ind,1].clamp(0,1)
   loss=F.smooth_l1_loss(err,err*0,beta=.05)+.04*F.binary_cross_entropy_with_logits(v[:,1],(err.detach().abs()<.14).float())
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   avg+=loss.detach()*len(ind);n+=len(ind)
 print('epoch',ep,n,float(avg/n),round(time.time()-start))
 torch.save(dict(state=net.state_dict(),optim=opt.state_dict(),epoch=ep),out+'/tmp.pt');os.replace(out+'/tmp.pt',out+'/resume.pt')
 torch.save(net.state_dict(),out+'/mechanism.pt')
 open('logs/link.used','w').writelines(x+'\n' for x in paths)
