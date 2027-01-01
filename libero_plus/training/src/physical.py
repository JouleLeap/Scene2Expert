from domain import *
import copy
from deploy.policy import grasp
names='body_pos body_quat geom_pos geom_quat site_pos site_quat geom_friction geom_condim geom_solimp geom_solref body_mass body_inertia body_ipos dof_frictionloss dof_damping jnt_stiffness jnt_solref actuator_gainprm actuator_biasprm actuator_ctrlrange geom_size geom_rbound geom_aabb site_size bvh_aabb'
class Physics:
 def __init__(self,e):
  self.e=e;self.m,self.d=md(e);self.robot=e.robots[0];self.ctrl=self.robot.controller
  self.base=Save(self.m,names);self.kp=self.ctrl.kp.copy();self.kd=self.ctrl.kd.copy()
 def restore(self):
  self.base.restore();self.ctrl.kp=self.kp.copy();self.ctrl.kd=self.kd.copy()
 def apply(self,b,r,z,t):
  m,d=self.m,self.d
  a=np.array([amplitude(j,t[j])*z[j] if t[j] else 0. for j in range(35)])
  ids=np.where((m.geom_group==0)&((m.geom_bodyid>=14)|(m.geom_bodyid<2)))[0]
  if t[23]:
   fac=(1+abs(a[23])*.01)**np.sign(a[23])
   bodies=np.where((np.arange(m.nbody)>=19)&(m.body_mass>0))[0]
   m.body_mass[bodies]*=fac;m.body_inertia[bodies]*=fac*(1+.13*a[23]/100)
   m.body_ipos[bodies]+=unit(r.normal(size=3))*.006*a[23]/100
  if t[24]:
   m.geom_condim[ids]=6
   fac=max(1.01,1+(amplitude(24,t[24])-1)*abs(z[24]))**np.sign(z[24])
   m.geom_friction[ids]*=fac*r.uniform(.9,1.1,(len(ids),3))
  if t[25]:
   m.geom_solref[ids,0]=max(.004,abs(a[25]));m.geom_solref[ids,0]*=.001
   m.geom_solref[ids,0]=np.maximum(.004,m.geom_solref[ids,0])
   m.geom_solref[ids,1]=1+z[25]*amplitude(25,t[25],'damping')*.01
   m.geom_solimp[ids,0]=.93-.13*z[25];m.geom_solimp[ids,1]=np.minimum(.998,m.geom_solimp[ids,0]+.06)
  if t[26]:
   mech=[j for j in range(9,m.njnt) if m.jnt_type[j]!=0]
   if not mech:t[26]=0;a[26]=0.
   for j in mech:
    l=m.jnt_dofadr[j];f=(1+(amplitude(26,t[26])-1)*abs(z[26]))**np.sign(z[26])
    m.dof_frictionloss[l]=(m.dof_frictionloss[l]+.035)*f;m.dof_damping[l]=(m.dof_damping[l]+.04)*f
    m.jnt_stiffness[j]=(.055 if m.jnt_type[j]==3 else .6)*f;m.jnt_solref[j,0]=max(.004,.016/f)
  if t[27]:
   f=1+a[27]*.01;m.actuator_gainprm[7:9,0]*=f;m.actuator_biasprm[7:9,1]*=f
   m.actuator_ctrlrange[:7]*=min(1,f);m.dof_damping[:7]*=f
   self.ctrl.kp=self.kp*f;self.ctrl.kd=self.kd*np.sqrt(f)
  if t[28]:
   for j in range(m.ngeom):
    if 'pad_collision' in m.geom(j).name:m.geom_pos[j,1]+=a[28]*.00016
  mj.mj_forward(m,d)
  return a
def measurement(p,mat,w,a,r,phase):
 k=a[29]*.001
 if k:
  p=p+k*(np.array([.62,.43*np.sin(.1*phase),-.38])+r.normal(size=3)*.35)
  p=np.round(p/(.3*k))*(.3*k)
  w=w+k*.3*(np.cos(.1*phase)+r.normal())
  mat=R.from_rotvec(k*4*np.array([.6,.25,.3*np.sin(.13*phase)])).as_matrix()@mat
 return p,mat,w
def chain(cmd,queue,a,r,l):
 u=cmd.copy()
 if a[28]:
  u[:3]+=a[28]*.001/.05*(np.array([.32,-.43,-.28*(u[-1]>0)])-.25*np.sign(u[:3]))
 if a[27]:u[-1]*=min(1,1+a[27]*.01)
 if a[30]:
  delay=abs(a[30]);delay=int(delay+r.random()+r.uniform(-.2,.2))
  if queue and r.random()<.031*abs(a[30]):u=queue[-1].copy()
  queue.append(u);u=queue[max(0,len(queue)-1-delay)]
 return np.clip(u,-1,1)
class Snapshot:
 def __init__(self,ph,r):
  self.ph=ph;self.r=r;self.rs=copy.deepcopy(r.bit_generator.state)
  self.spec=mj.mjtState.mjSTATE_INTEGRATION
  m,d=ph.m,ph.d;self.x=np.empty(mj.mj_stateSize(m,self.spec));mj.mj_getState(m,d,self.x,self.spec)
  self.g=ph.robot.gripper.current_action.copy()
  self.c={k:copy.deepcopy(v) for k,v in vars(ph.ctrl).items() if isinstance(v,(np.ndarray,bool,int,float))}
  self.clock=(ph.e.env.timestep,ph.e.env.cur_time)
 def restore(self):
  ph=self.ph;m,d=ph.m,ph.d
  mj.mj_setState(m,d,self.x,self.spec);mj.mj_forward(m,d)
  ph.robot.gripper.current_action=self.g.copy()
  for k,v in self.c.items():setattr(ph.ctrl,k,v.copy() if isinstance(v,np.ndarray) else v)
  ph.e.env.timestep,ph.e.env.cur_time=self.clock;self.r.bit_generator.state=self.rs
