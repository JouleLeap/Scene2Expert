import torch,glob,os,json,numpy as np,time,sys
from torch.nn import functional as F
from deploy.azimuth import Azimuth
device='cuda:5';torch.cuda.set_device(5);torch.manual_seed(992)
net=Azimuth().to(device,memory_format=torch.channels_last)
print('size',sum(p.numel() for p in net.parameters()))
opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
out='runs/yaw';os.makedirs(out,exist_ok=True)
epoch0=0
if os.path.exists(out+'/resume.pt'):
 ck=torch.load(out+'/resume.pt',weights_only=True);net.load_state_dict(ck['state']);opt.load_state_dict(ck['optim']);epoch0=ck['epoch']+1
data={};start=time.time()
for ep in range(epoch0,20):
 while True:
  paths=sorted(f for f in glob.glob('data/v9/*.npz') if '.tmp.' not in f)
  if len(paths)>=min(222,80+ep*15):break
  time.sleep(10)
 for path in paths:
  if path in data:continue
  d=np.load(path);y=d['y'];assert y.shape[1]==14
  x=torch.tensor(d['im'],device=device)
  meta=d['meta'];M=meta[:,3:12].reshape(-1,3,3)
  phi=np.arctan2(M[:,1,0],M[:,0,0])
  ctr=y[:,5:7];a=np.deg2rad(y[:,11])-phi
  lab=np.c_[y[:,0],ctr,y[:,7],np.sin(a),np.cos(a),np.sin(2*a),np.cos(2*a),y[:,13]].astype('f')
  data[path]=(x,torch.tensor(lab,device=device))
 print('loaded',len(paths))
 for group in opt.param_groups:group['lr']=.0016*(1+np.cos(np.pi*ep/20))/2+.000035
 n=0;S=0.
 order=np.random.default_rng(ep).permutation(len(paths))
 for start0 in range(0,len(order),10):
  X,Y=[torch.cat(t) for t in zip(*(data[paths[i]] for i in order[start0:start0+10]))]
  for ind in torch.randperm(len(X),device=device).split(512):
   x=X[ind];y=Y[ind];q=y[:,:4].clone();q[:,1:3]+=torch.randn_like(q[:,1:3])*3
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):v=net(x,q)
   ok=((y[:,1:3]-64).abs().amax(1)<56)&(y[:,8]>.8)
   yy=y[:,4:8]
   cost=F.smooth_l1_loss(v[:,:4],yy,beta=.18,reduction='none')
   loss=(cost.mean(1)*ok).mean()+F.binary_cross_entropy_with_logits(v[:,4],ok.float())*.1
   loss+=.05*F.binary_cross_entropy_with_logits(v[:,5],(ok&((v[:,2:4]-yy[:,2:]).detach().norm(dim=1)<.4)).float())
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
   n+=len(ind);S+=loss.detach()*len(ind)
 print('epoch',ep,n,float(S/n),round(time.time()-start))
 torch.save(dict(state=net.state_dict(),optim=opt.state_dict(),epoch=ep),out+'/tmp.pt');os.replace(out+'/tmp.pt',out+'/resume.pt')
 torch.save(net.state_dict(),out+'/yaw.pt')
 open('logs/yaw.used','w').writelines(x+'\n' for x in paths)
