import json
from physical import *
from sensor import Sensor,electrons
class Stress:
 def __init__(self,e,i,ss,mode):
  self.e=e;self.ph=Physics(e);self.r=r=np.random.default_rng(ss+9)
  self.m=None
  m,d=md(e);self.m,self.d=m,d
  q=queries(i,m)[0];self.b=q[0];n=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34]
  ids=r.choice(n,r.integers(6,14),replace=False)
  ix=(i*4+ss%1000-1)
  if mode in (3,8):ids=[1+ix%34]
  if mode==4:ids=r.choice(n,r.integers(8,15),replace=False)
  z,t=draw(r,ids,'new')
  if mode in (3,8):t[ids[0]]=1+(ix//34)%4
  if mode==4:
   for group in (range(1,15),[15,16,19,20,22],range(23,35)):
    g=r.choice(group);t[g]=r.integers(3,5);z[g]=r.choice([-1,1])*r.uniform(.89,1.02)
  if mode==5:
   # Local perturbation of the same assignment as either failed development case.
   pair=[json.load(open('runs/strong4/'+str(i)+'_'+str(j)+'.json')) for j in range(2)]
   around=[q for q in pair if not q['stable']] or pair
   q0=around[(ss%1000-1)%len(around)]
   t=np.array(q0['changes']['t'],dtype=np.uint8)
   for j in np.flatnonzero(t):
    z[j]=q0['changes']['a'][j]/amplitude(j,t[j])*r.uniform(.90,1.09)
  if mode==6:
   for j in [3,5,7,15,27,30,31,32,33]:
    t[j]=r.integers(2,5);z[j]=r.choice([-1,1])*r.uniform(.94,.98)
  if mode==7:
   g=18 if i in (0,10,11,12,19) or r.random()<.47 else 17
   for j in [g,r.choice([3,4,8,9,11]),r.choice([15,16,19,20]),r.choice([23,24,25,27,28,29,30,32,33])]:
    t[j]=r.integers(3,5);z[j]=r.choice([-1.,1.])*r.uniform(.94,.98)
  if mode==9:
   # Coupled low-light / exposure / movement and actuator, optical and object clearances.
   L=r.choice([3,4]);direction=r.choice([-1.,1.])
   group=[3,4,7,8,9,22,24,27,29,30,31,32] if (ss%2) else [5,11,12,15,16,20,23,25,28,33,34]
   span=r.uniform(.94,.98)
   for j in group:
    t[j]=L if j in (3,4,11,15,16,27,29,30) else r.integers(2,5)
    z[j]=span*(-1 if j in (9,11,27) else direction)
   if ss%2:
    z[7]=span;z[8]=span;z[30]=span;z[31]=span
  self.proposed=t.copy()
  details={}
  if t[17] or t[18]:
   from variant import variant
   f=17 if t[17] else 18
   if mode in (7,8):e.env.hard_reset=False
   details=variant(e,i,int(t[f]),ss,focus=f)
   if not details['mods']:t[f]=0
   self.ph=Physics(e);self.m,self.d=m,d=md(e);q=queries(i,m)[0];self.b=q[0]
  _,dwork=change(m,d,i,r,q,z,t)
  self.a=a=self.ph.apply(self.b,r,z,t)
  if details and mode in (7,8):a[f]=details['size' if f==17 else 'support']
  if mode in (8,9) and t[25]:
   m.geom_solimp[:,0]=np.minimum(m.geom_solimp[:,0],m.geom_solimp[:,1]-.005)
  self.hist=[];self.cmd=[];self.prev=[None,None];self.S=Sensor(e) if e.sim._render_context_offscreen is not None else None
  self.report=dict(shape=details,t=t.tolist(),a=a.tolist(),proposed=self.proposed.tolist())
  self.event=r.integers(48,147) if mode!=6 else r.integers(72,239)
  if mode==9:self.event=r.integers(113,347)
  self.report['event']=int(self.event);self.k=None
  self.report['work_delta']=dwork.tolist()
  if t[22]:
   d.qpos[:7]=np.clip(d.qpos[:7]+unit(r.normal(size=7))*a[22]*.016,m.jnt_range[:7,0],m.jnt_range[:7,1])
   d.qpos[7:9]=np.array([1.,-1.])*(.02083+a[22]*.00076)
   mj.mj_forward(m,d)
 def measure(self,ims,pro,l):
  a=self.a;r=self.r
  if self.S:
   for k in range(2):
    if np.any(a[:6]) or np.any(a[11:15]):ims[k]=self.S.sample(1-k,a,r,l*.11,self.b)
    if a[7] and self.prev[k] is not None:
     w=abs(a[7])*.5*np.linspace(.1,1.65,128,dtype=np.float32)[:,None,None];ims[k]=((1-w)*ims[k]+w*self.prev[k]).astype('uint8')
    self.prev[k]=ims[k].copy()
    ims[k]=electrons(ims[k],a,r,l*.11,k==1)
   self.hist.append(ims)
   if a[31]:
    L=round(abs(a[31]));ims=[self.hist[max(0,l-L-(l%3 if k else 0)+k)][k] if l else ims[k] for k in range(2)]
  p,M,w=measurement(pro[0],R.from_quat(pro[1]).as_matrix(),pro[2][0]-pro[2][1],a,r,l)
  return ims,[p,R.from_matrix(M).as_quat(),[w*.5,-w*.5]]
 def control(self,u,l,phase):
  a=self.a;d=self.d;d.xfrc_applied[self.b]=0
  if a[32] and l==self.event:
   d.xfrc_applied[self.b,:3]=np.array([1.,.4,.2])*self.m.body_mass[self.b]*a[32]*.4
   u=u.copy();u[0]+=a[32]*.02
  if a[33] and phase in ['close','squeeze','pinch']:
   if self.k is None:self.k=l
   if l-self.k<abs(a[33]):u=u.copy();u[-1]=-1
  if a[34] and phase in ['place','letgo','push']:u=u.copy();u[1]+=.18*a[34]
  return chain(u,self.cmd,a,self.r,l)
