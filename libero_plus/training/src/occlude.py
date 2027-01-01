from masks import *
from sensor import Sensor,electrons
def guard(e,r,b,t,target,h):
 m,d=md(e)
 j=m.body('guard').id
 # cylindrical obstacle translated along the camera-to-object ray; adjust height, keep foot on table
 p=d.cam_xpos[m.cam('agentview').id];v=unit(p[:2]-target[:2])
 gap=.112*(1-amplitude(20,t)*.01)
 dist=.049+.026+gap
 m.body_pos[j,:2]=target[:2]+dist*v
 z=target[2]-h;ray=(p[2]-target[2])/np.linalg.norm(p[:2]-target[:2])
 center=max(.045,z+dist*ray)
 lo,hi=.012,max(.09,center+.14)
 goal=amplitude(19,t)*r.uniform(.91,1.08)*.01
 def setheight(H):
  m.body_pos[j,2]=h+H*.5
  for g in np.where(m.geom_bodyid==j)[0]:
   m.geom_size[g,1]=H*.5;m.geom_rbound[g]=np.hypot(H*.5,m.geom_size[g,0]);m.geom_aabb[g,5]=H*.5
  mj.mj_forward(m,d)
  aa,gg,tg=masks(e,b);oc=(tg&gg).sum()/max(1,tg.sum())
  return float(oc),int(tg.sum())
 best=(2.,.05)
 for k in range(7):
  H=(lo+hi)*.5;oc,_=setheight(H)
  best=min(best,(abs(goal-oc),H))
  if oc<goal:lo=H
  else:hi=H
 oc,n=setheight(best[1])
 return oc,n,best[1],dist
def collect(e,i,b,c,ref,ss,a,tiers,out):
 r=np.random.default_rng(ss+1);m,d=md(e);h=tasks[i]['base'];P=d.xpos[b].copy()
 start=d.qpos.copy();ag=m.cam('agentview').id;p=m.cam_pos[ag].copy()
 tier=ss%4+1;t=tiers.copy();u=a.copy()
 t[20]=tier;u[20]=amplitude(20,tier)
 oc,n,H,gap=guard(e,r,b,tier,P,tasks[i]['base'])
 S=Sensor(e);records=[]
 for k in range(20):
  d.qpos[:]=start
  pt=ref.copy()+[r.uniform(-.175,.022),r.uniform(-.21,.21),r.uniform(.16,.30)]
  ik(m,d,pt,rot(r.uniform(-.5,.5)))
  m.cam_pos[ag]=p+r.normal(size=3)*.007
  mj.mj_forward(m,d)
  vis,mask,tg=masks(e,b)
  occluded=(tg&mask).sum()/max(1,tg.sum())
  tt=t.copy();uu=u.copy()
  tt[1]=1;uu[1]=np.linalg.norm(m.cam_pos[ag]-p)*100
  tt[19]=tier;uu[19]=occluded*100
  for j in [8,9,10,11,12,13,14]:
   if r.random()<.48:
    tt[j]=r.integers(1,5);uu[j]=amplitude(j,tt[j])*r.uniform(.82,1.04)*r.choice([-1,1])
  im=electrons(S.sample(True,uu,r,k*.2,b),uu,r,k*.2,False)
  cam=camera(None,None,h,1)
  lab=[c,1,*proj(cam,ref),*proj(cam,P),*(P-ref),0.,1]
  records.append((im,lab,tt,uu,ss,int(tg.sum()),int(vis.sum())))
 S.ini.restore();out.extend(records)
 m.cam_pos[ag]=p;d.qpos[:]=start;mj.mj_forward(m,d)
 return tier,oc,n,H,gap
