import time,numpy as np,torch,glob,os
from deploy.shelf import Slot
torch.cuda.set_device(5);torch.manual_seed(613)
m=Slot().cuda().to(memory_format=torch.channels_last);n=sum(x.numel() for x in m.parameters())
print(n);assert n<=5809
while True:
 paths=sorted(p for p in glob.glob('data/caddy/*.npz') if '.tmp.' not in p)
 if len(paths)==192:break
 time.sleep(10)
chunks=[np.load(p) for p in paths]
X,P,Y=[torch.tensor(np.concatenate([d[j] for d in chunks]),device='cuda',dtype=dtype) for j,dtype in [('im',torch.uint8),('pose',torch.float32),('y',torch.float32)]]
Y=(Y[:,:2]+Y.new_tensor([.43364,.14936]))*100
opt=torch.optim.AdamW(m.parameters(),lr=.003,fused=True);os.makedirs('runs/slot',exist_ok=True)
for ep in range(64):
 avg=0
 if ep in (43,56):opt.param_groups[0]['lr']*=.25
 for i in torch.randperm(len(Y),device='cuda').split(768):
  with torch.autocast('cuda',dtype=torch.bfloat16):y=m(X[i],P[i])
  loss=torch.nn.functional.smooth_l1_loss(y.float(),Y[i],beta=.1)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step();avg+=loss.detach()*len(i)
 print(ep,float(avg/len(Y)))
 torch.save(m.state_dict(),'runs/slot/slot.pt')
 open('logs/slot.used','w').writelines(f+'\n' for f in paths)
