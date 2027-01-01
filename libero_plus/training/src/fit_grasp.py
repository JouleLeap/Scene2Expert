import torch,numpy as np,glob,sys,os
from deploy.nets import Judge
import torch.nn.functional as F
def dataset(f):
 d=np.load(f);p=d['path'];w=p[:,:,:,3]
 oh=np.repeat(np.eye(24)[d['c']][:,None,:],16,axis=1)
 a,b=(34,24) if ('/a7/' in f or '/a8/' in f) else (24,14)
 disp=(p[:,:,a,:3]-p[:,:,b,:3])/.08
 o=np.repeat(d['o'][:,None,:],16,axis=1)
 x=np.concatenate([oh,w[:,:,([8,11,17,23,29,34] if a==34 else [8,11,14,17,20,24])]/.04,disp,o/.06],axis=-1)
 return np.c_[x.reshape(-1,36),d['out'][:,:,0].flatten()]
def train(run,sets):
 torch.set_num_threads(1);torch.manual_seed(771)
 paths=[f for s in sets for f in sorted(glob.glob('data/'+s+'/*.npz')) if '.tmp.' not in f]
 xy=torch.tensor(np.concatenate(list(map(dataset,paths))),dtype=torch.float32)
 print(xy.shape,xy[:,-1].mean())
 model=Judge();opt=torch.optim.AdamW(model.parameters(),lr=.003)
 for epoch in range(24):
  if epoch==19:opt.param_groups[0]['lr']=.0005
  loss=0
  for sl in torch.randperm(len(xy)).split(1024):
   d=xy[sl];pred=model(d[:,:-1]);l=F.binary_cross_entropy_with_logits(pred,d[:,-1])
   opt.zero_grad();l.backward();opt.step();loss+=l.item()*len(sl)
  print(epoch,loss/len(xy))
 os.makedirs('runs/'+run+'/deploy',exist_ok=True)
 torch.save(model.state_dict(),'runs/'+run+'/deploy/judge.pt')
 open('logs/'+run+'_judge.used','w').writelines(f+'\n' for f in paths)
train(sys.argv[1],sys.argv[2:])
