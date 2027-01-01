from sensor import *
from physical import Physics,measurement
from deploy.policy import grasp
import multiprocessing as mp
def intent(n,reg,k):
 o,y=grasp(n,reg)
 if n=='milk':o[2]=.09;y=1.55
 if n=='black_book':o[2]=.122
 if 'top_region' in reg and n=='akita_black_bowl':y=.84;o[:]=[-.043*np.sin(y),.043*np.cos(y),.021]
 if k=='wooden_cabinet_1_top_region':o[:]=[0,.042,.026];y=0.
 if 'bottom_region' in k:o[:]=[.044,0,.025];y=1.57
 if 'microwave' in k:o[:]=[0.,-.056,.067];y=1.57
 if 'rack' in k:o[2]=.123
 return o,y
def generate(ph,S,i,ss,N):
 seed(ss);r=np.random.default_rng(ss);m,d=ph.m,ph.d
 steps=[s for s in tasks[i]['steps'] if s[0]=='move']
 qs=[q for q in queries(i,m) if q[1]<16]
 assert len(steps)==len(qs)
 ims=[];cond=[];labels=[];tiers=[];amps=[];pose=[]
 for rep in range(N//16):
  S.ini.restore();ph.restore();setup(ph.e,i,True)
  j=r.integers(len(qs));q=qs[j];b,c,ref=q;_,n,pick,k,drop,reg=steps[j]
  z,t=draw(r,[j for j in (15,16,19,20,21,23,24,25) if r.random()<.42])
  angle,shift=change(m,d,i,r,q,z,t)
  a=ph.apply(b,r,z,t)
  settle(m,d,135)
  old=d.qpos[:9].copy();target=d.xpos[b].copy()-[0,0,z0[c]]
  for u in range(16):
   mask=r.uniform(.09,.44)
   z2,t2=draw(r,[j for j in (3,4,5,6,8,9,10,11,12,13,14,29) if r.random()<mask])
   amp=a+np.array([amplitude(j,t2[j])*z2[j] if t2[j] else 0 for j in range(35)])
   o,y=intent(n,reg,k)
   if n!='akita_black_bowl' and c not in (0,1,13):
    yaw=np.deg2rad(angle)+r.normal()*.09 if r.random()<.76 else 0.
    o=R.from_euler('z',yaw).apply(o);y=(y+yaw+1.44)%np.pi-1.44
   elif n=='akita_black_bowl' and r.random()<.25:
    y=r.uniform(-1.35,1.52);o[:2]=r.choice([-1,1])*np.array([-.044*np.sin(y),.044*np.cos(y)])
   err=r.normal(size=3)*[.016,.016,.009]*(1.7 if u%5==0 else .8)
   nominal=target+err
   a0=nominal+o
   h=r.uniform(.043,.104)
   pt=a0+[0,0,h]+r.normal(size=3)*.0036
   d.qpos[:9]=old;d.qpos[7:9]=[.0395,-.0395]
   ik(m,d,pt,R.from_rotvec(r.normal(size=3)*.045).as_matrix()@rot(y))
   im=electrons(S.sample(0,amp,r,rep+.53*u,b),amp,r,u*.32,True)
   P=d.site('gripper0_grip_site').xpos;T=d.body('robot0_right_hand').xmat.reshape(3,3)
   p,T1,w=measurement(P,T,.079,amp,r,u)
   ytrue=T1.T@(target-P)-T1.T@(nominal-p)
   valid=float(np.linalg.norm(P-pt)<.024 and np.linalg.norm(ytrue)<.055 and T1[2,2]<-.91)
   ims.append(im);cond.append([c,*(T1.T@o),*(T1.T@(nominal-p)),*T1[2]])
   labels.append([*ytrue,valid]);pose.append([*target,*p,*P,*T1.flatten()]);tiers.append(t2+t);amps.append(amp)
 return dict(im=np.array(ims),cond=np.array(cond,'f'),y=np.array(labels,'f'),tiers=np.array(tiers),amp=np.array(amps,'f'),pose=np.array(pose,'f'),ss=ss)
def work(k):
 i=ids[k%len(ids)];s=k//len(ids)
 e=make(i,True,k%8);S=Sensor(e);ph=Physics(e)
 try:
  for rep in range(reps):
   ss=start+k*10000+rep;fn=f'data/{folder}/{i:02}_{s}_{rep:02}'
   if os.path.exists(fn+'.npz'):continue
   t0=time.time();x=generate(ph,S,i,ss,size)
   np.savez(fn+'.tmp.npz',**x);os.replace(fn+'.tmp.npz',fn+'.npz')
   print(k,rep,i,ss,x['y'][:,3].mean(),round(time.time()-t0,2))
 finally:e.close()
if __name__=='__main__':
 ids=[i for i,t in enumerate(tasks) if any(k[0]=='move' for k in t['steps'])]
 folder=sys.argv[1];start,reps,size,copies=map(int,sys.argv[2:6])
 print(ids,len(ids)*copies*reps)
 os.makedirs('data/'+folder,exist_ok=True)
 with mp.Pool(min(65,len(ids)*copies)) as p:p.map(work,range(len(ids)*copies),chunksize=1)
