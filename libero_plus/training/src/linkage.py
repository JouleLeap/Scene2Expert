from action_data import *
from variant import variant
from sensor import Sensor,electrons
parts={0:('flat_stove_1_button',0),19:('flat_stove_1_button',0),1:('white_cabinet_1_bottom_level',3),2:('microwave_1_microjoint',4),10:('wooden_cabinet_1_middle_level',1),11:('wooden_cabinet_1_top_level',2)}
def view(i):
 p=tasks[i]['steps'][0]
 if i in (0,19):return [*p[1],.215]
 if i in (10,11):return [0.,-.1,.318]
 if i==1:return [0.,.0,.273]
 return [-.03,.046,.306]
def makeone(k):
 i=[0,1,2,10,11,19][k%6];seed(112000000+k)
 e=make(i,True,k%6);L=k//6%4+1
 try:
  if k<24:
   var=variant(e,i,L,112000000+k,focus=18);e.env.hard_reset=False
  else:var={}
  m,d=md(e);base=Physics(e);S=Sensor(e);h=tasks[i]['base']
  name,cls=parts[i];j=m.joint(name).id;addr=m.jnt_qposadr[j];lo,hi=m.jnt_range[j]
  b=m.jnt_bodyid[j]
  for q in range(7):
   path=f'data/link/{k:02}_{q:02}'
   if os.path.exists(path+'.npz'):continue
   st=time.time();R0=112000000+k*100000+q*1000;r=np.random.default_rng(R0);seed(R0)
   X=[];Y=[];C=[];U=[];A=[];extra=[]
   for l in range(32):
    S.ini.restore();base.restore();setup(e,i,True)
    pick=queries(i,m)[0]
    z,t=draw(r,[n for n in (15,16,20,24,25,26,27) if r.random()<.34 or n==26])
    angle,dp=change(m,d,i,r,pick,z,t);a=base.apply(b,r,z,t)
    # Exercise the specified individual linkage including spring preload.
    t[21]=r.integers(1,5);v=amplitude(21,t[21])*r.uniform(.75,1.15)*.01
    v=min(.995,(1-v) if r.random()<.5 else v)
    old=d.qpos[addr];d.qpos[addr]=lo+v*(hi-lo);d.qvel[m.jnt_dofadr[j]]=r.uniform(-.12,.12)*(hi-lo)
    a[21]=100*(d.qpos[addr]-old)/(hi-lo)
    settle(m,d,105);arm=d.qpos[:9].copy()
    actual=d.qpos[addr];linkxyz=d.xpos[b].copy()
    pos=np.array(view(i))+[0,0,h]+dp
    for obs in range(12):
     d.qpos[:9]=arm
     pt=pos+r.normal(size=3)*(.012 if obs<6 else .055)
     ik(m,d,pt,rot(r.normal()*(.10 if obs<6 else .35)))
     P,T,w=read(m,d)
     zz,tt=draw(r,[n for n in (1,2,3,4,5,6,8,9,10,11,12,13,14) if r.random()<.28]);uu=a.copy()
     for n in np.flatnonzero(tt):uu[n]=zz[n]*amplitude(n,tt[n])
     frames=[]
     for ag in (0,1):
      phi=1.3+obs*.46;px=S.sample(ag,uu,r,phi,b);frames.append(electrons(px,uu,r,phi,not ag))
     X.append(frames);C.append([cls,*(P-[0,0,h]),*T.flatten()])
     Y.append([actual,actual/(hi if cls==0 else lo)])
     extra.append([*linkxyz,*pt,*(d.qpos[:7]-arm[:7]),m.dof_frictionloss[m.jnt_dofadr[j]],m.dof_damping[m.jnt_dofadr[j]]])
     U.append(t+tt);A.append(uu)
   np.savez(path+'.tmp.npz',im=np.array(X),y=np.array(Y,'f'),cond=np.array(C,'f'),tiers=U,amp=A,ss=R0,meta=extra,variant=json.dumps(var));os.replace(path+'.tmp.npz',path+'.npz')
   print(i,k,q,round(time.time()-st,2))
 finally:e.close()
if __name__=='__main__':
 import json
 os.makedirs('data/link',exist_ok=True)
 with mp.Pool(36) as pool:pool.map(makeone,range(48),chunksize=1)
