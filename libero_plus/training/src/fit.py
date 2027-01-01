import sys,glob,os,time,numpy as np,torch
from deploy.nets import Finder
def suite_group(f):
 num=int(os.path.basename(f).split('_')[0])
 if '/v12/' in f:return 1
 if '/v10/' in f:num=[0,3,4,5,6,7,8,11][num%8]
 return num//10
def fit(which,run,src,epochs,init=None):
 device_index=6 if which==0 and run in ("cnn3","cnn4","cnn5") else which
 torch.cuda.set_device(device_index);device='cuda';torch.manual_seed(71722+which);torch.set_num_threads(1)
 net=Finder().to(device,memory_format=torch.channels_last)
 if init:net.load_state_dict(torch.load(f'runs/{init}/deploy/v{which}.pt',map_location=device,weights_only=True))
 print('params',sum(q.numel() for q in net.parameters()))
 opt=torch.optim.AdamW(net.parameters(),lr=.0016,fused=True)
 B=384;start=time.time();used=set();N=0;checkpoint='runs/'+run;os.makedirs(checkpoint+'/deploy',exist_ok=True)
 resume=f'{checkpoint}/resume{which}.pt'
 begin=0
 if os.path.exists(resume):
  ck=torch.load(resume,map_location=device,weights_only=True);net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);begin=ck['epoch']+1
 # a suite per card
 cache=[];files=[]
 for epoch in range(begin,int(epochs)):
  files_new=[]
  for name in src.split(','):
   files_new+=sorted(f for f in glob.glob('data/'+name+'/*.npz') if '.tmp.' not in f and suite_group(f)==which and f not in used)
  for f in files_new:
   d=np.load(f);im=torch.from_numpy(d['im']).to(device);y=torch.from_numpy(d['y']).to(device)
   cache.append((im,y));used.add(f);files.append(f);N+=len(im)
  print('loaded',epoch,len(files),N,round(time.time()-start))
  if epoch<int(epochs)*.66:lr=.0016 if init is None else .00065
  else:lr=.00065*(int(epochs)-epoch)/max(1,int(epochs)*.34)
  for g in opt.param_groups:g['lr']=lr*float(os.getenv('LRSCALE','1'))
  loss_sum=0.;n=0
  # Interleave shards, bound temporary storage
  ids=np.random.default_rng(epoch).permutation(len(cache))
  for j in range(0,len(ids),24):
   chunk=[cache[u] for u in ids[j:j+24]]
   X,Y=(torch.cat(a) for a in zip(*chunk));order=torch.randperm(len(X),device=device)
   for sl in order.split(B):
    x,y=X[sl],Y[sl];opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):o=net(x,y)
    loss=net.loss(o,y)
    loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
    loss_sum=loss_sum+loss.detach()*len(sl);n+=len(sl)
   del X,Y
  print('epoch',epoch,N,lr,loss_sum.item()/n,round(time.time()-start))
  path=f'{checkpoint}/deploy/v{which}.pt'
  torch.save(net.state_dict(),path+'.tmp');os.replace(path+'.tmp',path)
  torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=epoch),resume+'.tmp');os.replace(resume+'.tmp',resume)
  with open(f'logs/{run}_{which}.used','a') as f:f.writelines(x+'\n' for x in files_new)
if __name__=='__main__':fit(int(sys.argv[1]),*sys.argv[2:])
