import torch,glob,os,json,numpy as np,time,sys
from torch.nn import functional as F
from deploy.scene import Trigger,scale
device='cuda:6'
torch.cuda.set_device(6)
torch.manual_seed(217)
net=Trigger().to(device,memory_format=torch.channels_last)
print('size',sum(p.numel() for p in net.parameters()))
opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
out='runs/trigger';os.makedirs(out,exist_ok=True)
epoch0=0
if os.path.exists(out+'/resume.pt'):
 d=torch.load(out+'/resume.pt',weights_only=True);net.load_state_dict(d['state']);opt.load_state_dict(d['optim']);epoch0=d['epoch']+1
data={};tasks=json.load(open('deploy/tasks.json'));H=np.array([t['base'] for t in tasks])
start=time.time()
for ep in range(epoch0,28):
 paths=sorted(f for f in glob.glob('data/context/*.npz') if 'tmp' not in f)
 if len(paths)<180: 
  while len(paths)<180:
   time.sleep(10);paths=sorted(f for f in glob.glob('data/context/*.npz') if 'tmp' not in f)
 for path in paths:
  if path in data:continue
  d=np.load(path);c=d['cond'];c[:,0]=H[c[:,0].astype(int)]
  x=torch.tensor(d['im'][:,:2],device=device);p=torch.tensor(c[:,:13],device=device)
  y=torch.tensor(d['y']/scale,device=device,dtype=torch.float32)
  data[path]=(x,p,y)
 print('loaded',len(data))
 for group in opt.param_groups:group['lr']=.0013*(1+np.cos(np.pi*ep/28))/2+.000035
 n=0;S=0.
 order=np.random.default_rng(ep).permutation(len(paths))
 for start0 in range(0,len(order),12):
  X,P,Y=[torch.cat(t) for t in zip(*(data[paths[i]] for i in order[start0:start0+12]))]
  for ind in torch.randperm(len(X),device=device).split(256):
   x=X[ind];p=P[ind];y=Y[ind]
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):v=net(x,p)
   loss=F.smooth_l1_loss(v[:,:6],y,beta=.06,reduction='none')
   loss=(loss*loss.new_tensor([2.,2.,1.4,.2,.2,2.])).mean()+F.binary_cross_entropy_with_logits(v[:,6],(y[:,2].abs()>.28).float())*.06
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
   n+=len(ind);S+=loss.detach()*len(ind)
 print('epoch',ep,n,float(S/n),round(time.time()-start))
 torch.save(dict(state=net.state_dict(),optim=opt.state_dict(),epoch=ep),out+'/tmp.pt');os.replace(out+'/tmp.pt',out+'/resume.pt')
 torch.save(net.state_dict(),out+'/trigger.pt')
 open('logs/trigger.used','w').writelines(x+'\n' for x in paths)
