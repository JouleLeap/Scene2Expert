from functools import lru_cache
import os,numpy as np
try:
 from .camera import kinds,z0,camera,proj,unproj
except ImportError:
 from camera import kinds,z0,camera,proj,unproj
@lru_cache(None)
def model(root,idx):
 import torch
 try:from .nets import Finder,Judge,Fuse
 except ImportError:from nets import Finder,Judge,Fuse
 torch.set_num_threads(1)
 path=os.path.join(root,idx+'.pt')
 net=Judge() if idx=='judge' else Fuse() if idx=='fusion' else Finder()
 net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
 return net.eval()
def localize(p,n,x,root):
 import torch
 idx=['Long','Goal','Object','Spatial'].index(p.plan['suite']);c=kinds.index(n)
 h=p.base;ref=x+[0,0,h+z0[c]]
 net=model(root,'v'+str(idx))
 samples=p.views[-3:]
 if p.scan is not None:samples=[p.scan,*samples[-2:]];p.scan=None
 cond=[];cams=[];images=[]
 for w,P,T in samples:
  cam=camera(P+[0,0,h],T,h,0)
  cams.append(cam);cond.append([c,0,*proj(cam,ref)]);images.append(w)
 with torch.no_grad():
  o=net(torch.from_numpy(np.stack(images)),torch.tensor(cond,dtype=torch.float32))
  out=net.decode(o).numpy()
 if idx in (0,1):
  with torch.no_grad():
   n0=model(root,'near'+str(idx))
   o=n0(torch.from_numpy(np.stack(images)),torch.tensor(cond,dtype=torch.float32))
   near=n0.decode(o).numpy()
   estimates=[unproj(cam,q[:2],ref[2])-ref for cam,q in zip(cams,near)]
   if np.linalg.norm(np.median(estimates,0)[:2])<.031 and abs(np.median(near[:,2]))<.47 and np.median(near[:,5])>.81:
    out=near
    # Keep calibration for nominal clearances when both networks see a central target.
    if np.median(out[:,5])>.86:
     p.angle=0.;delta=np.median(estimates,0);prob=np.median(out[:,5])
     p.pred.append([n,np.round(delta,5).tolist(),round(float(prob),3)])
     return x+delta*(.94 if np.linalg.norm(delta[:2])>.025 else .84 if idx==0 else .63)
 # Recover world x,y by intersecting the predicted ray with the object plane.
 vals=[]
 for cam,pr in zip(cams,out):
  z=pr[2]*.025
  if abs(z)<.012:z=0.
  val=unproj(cam,pr[:2],ref[2]+z)-ref
  vals.append(val)
 delta=np.median(vals,axis=0);prob=np.median(out[:,5])
 if os.path.exists(os.path.join(root,'fusion.pt')):
  feat=[]
  for cam,pr,sample in zip(cams,out,samples):
   P,M,f=cam;T=sample[2]
   ray=M@np.r_[(pr[:2]-64)/f,-1]
   base=unproj(cam,pr[:2],ref[2])-ref
   feat.append(np.r_[c,base[:2]*10,pr[2:],ray[:2],(P-ref)*4,T[0,0],T[1,0]])
  with torch.inference_mode():
   u=model(root,'fusion')(torch.tensor(np.array(feat)[None],dtype=torch.float32))[0].numpy()
  p.angle=.5*np.arctan2(u[3],u[4])
  p.reliability=1/(1+np.exp(-np.clip(float(u[5]),-25,25)))
  p.pred.append(['fusion',np.round(u.astype(float),4).tolist()])
  # Avoid extrapolating on small disagreements with the placement reference.
  if np.linalg.norm(delta[:2])>.02 or np.linalg.norm(u[:2])>.25:
   blend=.32 if p.reliability>.5 else .48
   if abs(delta[2])<.006 and abs(u[2])>.12:delta[2]=u[2]*.06
   delta=delta*(1-blend)+u[:3]*.1*blend
  if abs(delta[2])<.009:delta[2]=0.
 p.pred.append([n,np.round(delta,5).tolist(),round(float(prob),3)])
 if not np.isfinite(delta).all() or prob<.38:return x
 if np.linalg.norm(delta[:2])>.165 and prob<.53:return x
 weight=.84 if p.plan['suite'] in ['Long','Object'] else .63
 if np.linalg.norm(delta[:2])>.025:weight=.97
 offset=np.clip(delta*weight,-.178,.178)
 offset[2]=np.clip(offset[2],-.055,.055)
 return x+offset
def judge(n,records,o,root):
 import torch
 net=model(root,'judge')
 rs=records
 w=[rs[min(len(rs)-1,k)][1] for k in (3,6,9,12,15,19)]
 d=rs[-1][0]-rs[min(9,len(rs)-1)][0]
 x=np.r_[np.eye(24)[kinds.index(n)],np.asarray(w)/.04,d/.08,o/.06]
 with torch.no_grad():return float(net(torch.tensor(x[None],dtype=torch.float32)).sigmoid().item())
