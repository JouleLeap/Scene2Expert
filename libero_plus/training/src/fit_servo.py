import os,time,torch,glob,numpy as np,sys
from servo import Servo
from torch.nn import functional as F
torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(37844)
out='runs/servo';os.makedirs(out,exist_ok=True)
model=Servo().to('cuda',memory_format=torch.channels_last)
print('size',sum(p.numel() for p in model.parameters()))
opt=torch.optim.AdamW(model.parameters(),lr=.0015,fused=True)
start=time.time();E=32;begin=0;data={}
if os.path.exists(out+'/resume.pt'):
 ck=torch.load(out+'/resume.pt',weights_only=True);opt.load_state_dict(ck['opt']);model.load_state_dict(ck['net']);begin=ck['epoch']+1
for ep in range(begin,E):
 while True:
  paths=sorted(p for p in glob.glob('data/servo/*.npz') if 'tmp' not in p)
  if len(paths)>=(185 if ep<4 else 370):break
  time.sleep(6)
 for path in paths:
  if path in data:continue
  d=np.load(path)
  data[path]=[torch.tensor(d[j],device='cuda') for j in ['im','cond','y']]
 for g in opt.param_groups:g['lr']=.000035+.0014*(.5+.5*np.cos(np.pi*ep/E))
 n=0;L=0.;rr=np.random.default_rng(ep).permutation(len(paths))
 for i in range(0,len(paths),14):
  X,P,Y=[torch.cat(st) for st in zip(*(data[paths[j]] for j in rr[i:i+14]))]
  for sl in torch.randperm(len(X),device='cuda').split(384):
   x=X[sl];p=P[sl];y=Y[sl]
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):u=model(x,p)
   cost=F.smooth_l1_loss(u[:,:3],y[:,:3]*50,beta=.13,reduction='none')
   loss=(cost*y[:,3:]*cost.new_tensor([1.,1.,.7])).mean()+.06*F.binary_cross_entropy_with_logits(u[:,3],y[:,3])
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),4);opt.step()
   L+=loss.detach()*len(y);n+=len(y)
 print('epoch',ep,n,float(L/n),round(time.time()-start))
 torch.save(dict(opt=opt.state_dict(),net=model.state_dict(),epoch=ep),out+'/tmp.pt');os.replace(out+'/tmp.pt',out+'/resume.pt')
 torch.save(model.state_dict(),out+'/servo.pt')
 if ep in (8,16,24,31):torch.save(model.state_dict(),out+'/e'+str(ep)+'.pt')
 open('logs/servo.used','w').writelines(x+'\n' for x in paths)
