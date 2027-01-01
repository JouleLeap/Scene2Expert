from base import *
from checklist import draw,amplitude
from deploy.camera import *
from deploy.policy import rot,heights
from evaluate import seed,setup,tasks
def unit(x):return x/(np.linalg.norm(x)+1e-10)
def qmat(q):return R.from_quat(q[[1,2,3,0]]).as_matrix()
def quat(A):return R.from_matrix(A).as_quat()[[3,0,1,2]]
def ik(m,d,pos,T,rounds=10):
 j=np.zeros((6,m.nv));idx=m.site('gripper0_grip_site').id
 for _ in range(rounds):
  mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
  hand=d.xmat[m.body('robot0_right_hand').id].reshape(3,3);p=d.xpos[m.body('gripper0_eef').id]
  # eef body and site share origin
  err=np.empty(6);err[:3]=pos-p;err[3:]=R.from_matrix(T@hand.T).as_rotvec()
  if err@err<1e-7:break
  mj.mj_jac(m,d,j[:3],j[3:],p,m.body('gripper0_eef').id)
  a=j[:,:7];dq=a.T@np.linalg.solve(a@a.T+np.eye(6)*.0015,err)
  d.qpos[:7]=np.clip(d.qpos[:7]+dq/max(1,np.max(abs(dq))/.36),m.jnt_range[:7,0]+.01,m.jnt_range[:7,1]-.01)
 mj.mj_fwdPosition(m,d)
def queries(i,m):
 t=tasks[i];out=[]
 def add(n,ref,idx=1):
  b=m.body(n+'_'+str(idx)+'_main').id;c=kinds.index(n)
  out.append((b,c,np.array(ref)+[0.,0.,t['base']+z0[c]]))
 for j,step in enumerate(t['steps']):
  k=step[0]
  if k=='move':
   n,ref=step[1:3];add(n,ref,2 if i==3 and j else 1)
  elif k in ('push','turn','open'):add(dict(push='plate',turn='flat_stove',open='wooden_cabinet')[k],step[1]+[0])
 for j,step in enumerate(t['steps']):
  if step[0]=='move':
   n=step[3]
   if n.startswith('plate'):add('plate',step[4][:2]+[0],int(n[-1]))
   if n.startswith('basket'):add('basket',[0,.26,0])
 return out
class Save:
 def __init__(self,m,names):
  self.m=m;self.d={n:getattr(m,n).copy() for n in names.split()}
 def restore(self):
  for n,a in self.d.items():getattr(self.m,n)[:]=a
def change(m,d,i,r,q,z,t):
 a=lambda n,k=None:amplitude(n,t[n],k)*z[n]
 b,c,ref=q;h=tasks[i]['base'];axis=unit(r.normal(size=2));H=a(15)*.001
 Rz=R.from_euler('xyz',[*(axis*a(15,'tilt')),a(15,'yaw')],degrees=True).as_matrix()
 shift=np.r_[unit(r.normal(size=2))*a(15,'xy')*.001,H]
 o=np.array([0.,0.,h])
 if t[15]:
  support=2 if h==.4368 else 1
  m.body_pos[support]=Rz@(m.body_pos[support]-o)+o+shift
  m.body_quat[support]=quat(Rz@qmat(m.body_quat[support]))
  for n in range(m.nbody):
   if m.body(n).name.endswith('_main') and m.body_jntnum[n]==0:
    m.body_pos[n]=Rz@(m.body_pos[n]-o)+o+shift;m.body_quat[n]=quat(Rz@qmat(m.body_quat[n]))
  for j in range(m.nsite):
   if m.site_bodyid[j] in (0,1) and 'region' in m.site(j).name and m.site_bodyid[j]==0:
    m.site_pos[j]=Rz@(m.site_pos[j]-o)+o+shift;m.site_quat[j]=quat(Rz@qmat(m.site_quat[j]))
 objs={m.jnt_bodyid[j]:d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j]+7] for j in range(9,m.njnt) if m.jnt_type[j]==0}
 angle=0.;offset=np.zeros(2)
 if t[16]:
  if b not in objs:t[16]=0
  else:
   offset=unit(r.normal(size=2))*a(16)*(.08 if i<30 else .042);angle=a(16,'yaw')
   group=r.random()<.4 or i>=30
   for n,v in objs.items():
    if group or n==b:v[:2]+=offset
    if n==b or (not group and r.random()<.4):v[3:]=quat(R.from_euler('z',angle,degrees=True).as_matrix()@qmat(v[3:]))
 if t[19] or t[20]:
  near=[n for n in objs if n!=b and not any(k in m.body(n).name for k in ('basket','caddy','plate','frypan'))]
  if near and b in objs and i not in [32,36,37,38,39]:
   u=objs[r.choice(near)];ang=r.uniform(-.45,.45) if t[19] else r.uniform(-np.pi,np.pi)
   u[:2]=objs[b][:2]+np.array([np.cos(ang),np.sin(ang)])*(.072+.068*(1-abs(a(20))*.01))
  else:t[19]=t[20]=0
 for v in objs.values():
  if t[15]:
   v[:3]=Rz@(v[:3]-o)+o+shift;v[3:]=quat(Rz@qmat(v[3:]))
 if t[21]:
  mech=[j for j in range(9,m.njnt) if m.jnt_type[j]!=0]
  if mech:
   j=r.choice(mech);lo,hi=m.jnt_range[j];l=m.jnt_qposadr[j];d.qpos[l]=np.clip(d.qpos[l]+np.sign((lo+hi)/2-d.qpos[l])*(hi-lo)*abs(a(21))*.01,lo,hi)
   d.qvel[m.jnt_dofadr[j]]=(hi-lo)*a(21)*.003
  else:t[21]=0
 mj.mj_forward(m,d)
 return angle,shift
def settle(m,d,steps=165):
 # gravity compensation on arm only
 d.ctrl[7:9]=[.04,-.04]
 for j in range(0,steps,5):
  d.ctrl[:7]=d.qfrc_bias[:7]-6*d.qvel[:7]
  mj.mj_step(m,d,nstep=5)
 mj.mj_forward(m,d)
def geom_scale(m,b,f):
 gs=np.where(m.geom_bodyid==b)[0];meshes=set()
 if m.body_mass[b]>0:
  m.body_mass[b]*=f**3;m.body_inertia[b]*=f**5;m.body_ipos[b]*=f
 for g in gs:
  m.geom_pos[g]*=f;m.geom_size[g]*=f;m.geom_rbound[g]*=f;m.geom_aabb[g]*=f
  if m.geom_type[g]==7:meshes.add(int(m.geom_dataid[g]))
 for j in meshes:
  m.mesh_vert[m.mesh_vertadr[j]:m.mesh_vertadr[j]+m.mesh_vertnum[j]]*=f
 m.site_pos[m.site_bodyid==b]*=f;m.site_size[m.site_bodyid==b]*=f
 a=m.body_bvhadr[b]
 if a>=0:m.bvh_aabb[a:a+m.body_bvhnum[b]]*=f
 return meshes
