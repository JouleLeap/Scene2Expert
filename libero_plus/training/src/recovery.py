from action_data import *
from deploy.policy import Policy
import json
def sample(ph,i,ss):
 e=ph.e;m,d=ph.m,ph.d
 seed(ss);r=np.random.default_rng(ss);ph.restore();setup(e,i,True)
 tsk=tasks[i];step=tsk['steps'][1];p=Policy(tsk['suite'],tsk['language'])
 b,c,ref=queries(i,m)[1];kind=kinds[c];o,y=grasp(kind,step[5]);o[2]-=z0[c]
 z,t=draw(r,[23,24,27,29,32,33,34])
 t[34]=ss%4+1;t[33]=ss%4+1
 a=ph.apply(b,r,z,t)
 record=[];hist=[];queue=[];imgs=[];injected=False;events=[]
 bias=unit(r.normal(size=2))*.025*a[34];prev=''
 for l in range(540):
  P,T,w=read(m,d);pose=measurement(P,T,w,a,r,l)
  u=p.step(None,None,pose[0],R.from_matrix(pose[1]).as_quat(),[pose[2]*.5,-pose[2]*.5])
  if p.phase!=prev:
   prev=p.phase;events.append((l,prev));imgs.append(e.sim.render(128,128,camera_name='robot0_eye_in_hand'))
  if p.events and p.phase in ('descend','align') and len(record)>0 and p.phase=='descend':
   if P[2]<tsk['base']+o[2]+z0[c]+.05:break
  if not p.events and p.phase in ('place','release','pull','letgo','twist'):
   if p.phase=='pull':u[1]-=min(.5,.23*abs(a[34]))
   else:u[:2]+=bias*18
   injected=True
  if not p.events and p.phase=='carry' and a[33]>0 and np.linalg.norm(P[:2]-p.goal[:2])<abs(a[33])*.012:u[6]=-1
  u=np.clip(u,-1,1);e.step(u)
  record.append(np.r_[P,w,u,d.xpos[b],d.ncon,0.])
  if p.done:break
 if not injected:t[34]=0
 target=d.xpos[b]+o
 if i==11:
  y=.78;o[:2]=[-.031,.031];target=d.xpos[b]+o
 origin=d.xpos[b].copy();snap=Snapshot(ph,r)
 variations=np.vstack([np.zeros((1,4)),r.normal(size=(15,4))*[.008,.009,.008,.12]])
 traces=[];outs=[]
 for j,var in enumerate(variations):
  snap.restore();eff=a if j else np.zeros(35);path=[];queue=[]
  for l in range(32):
   P,T,w=measurement(*read(m,d),eff,r,l)
   pt=target+var[:3];angle=y+var[3]
   if l>=15:pt=pt+[0,0,.095]
   when=5+(round(eff[33]) if 1<=j<=5 else 0)
   g=-1 if l<when or (j in (6,7) and l>=21-abs(eff[33])) else 1
   if j==8:g=g*.22
   if l==17:
    d.xfrc_applied[b,0]=eff[32]*.4*m.body_mass[b]
   u=np.r_[np.clip((pt-P)*24,-.7,.7),np.clip(R.from_matrix(rot(angle)@T.T).as_rotvec()*2,-.6,.6),g]
   cmd=chain(u,queue,eff,r,l);e.step(cmd);d.xfrc_applied[b,:]=0
   path.append(np.r_[P,w,cmd,d.xpos[b],d.ncon,0.])
  delta=d.xpos[b]-origin;traces.append(path);outs.append([delta[2]>.032,*delta])
 return dict(ss=ss,i=i,tiers=t,amp=a,x=snap.x,g=snap.g,history=np.pad(record,((0,540-len(record)),(0,0))),c=c,hard=1,o=o,y=y,err=variations,path=np.array(traces,np.float32),out=np.array(outs),phase=17,events=json.dumps(events),images=np.pad(np.array(imgs[:52]),((0,52-min(len(imgs),52)),(0,0),(0,0),(0,0))))
def worker(k):
 i=[0,3,4,5,6,7,8,11][k%8];ss=16000000+k*10000;seed(ss);e=make(i,True,k%6);ph=Physics(e)
 try:
  for j in range(4):
   path=f'data/a5/{k:02}_{j:02}'
   if os.path.exists(path+'.npz'):continue
   st=time.time();vals=[sample(ph,i,ss+j*4+l) for l in range(4)]
   x={key:np.stack([v[key] for v in vals]) for key in vals[0]}
   np.savez(path+'.tmp.npz',**x);os.replace(path+'.tmp.npz',path+'.npz')
   print(i,k,j,round(time.time()-st),x['out'][:,:,0].mean())
 finally:e.close()
if __name__=='__main__':
 os.makedirs('data/a5',exist_ok=True)
 with mp.Pool(24) as pool:pool.map(worker,range(24),chunksize=1)
