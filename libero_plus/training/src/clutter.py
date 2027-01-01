from variant import *
from sensor import Sensor,electrons
from physical import Physics
from masks import masks
from action_data import read
def create(e,i,L,ss):
 r=np.random.default_rng(ss)
 root=ET.fromstring(e.env.model.get_xml());b,c,ref=queries(i,md(e)[0])[0]
 h=tasks[i]['base'];u=L-1;gap=.112*(1-amplitude(20,L)*.01)
 # A pair of small canisters with different band marking from the intended referent
 w=.025+.002*L;H=.084+.023*L;count=L+1
 tone=np.array([.12,.104,.095]) if i>=30 or i==13 else np.array([.82,.36,.21])
 sim=[.24,.48,.68,.84][u];col=sim*tone+(1-sim)*np.array([.1,.42,.89])
 for j in range(count):
  n='guard' if not j else 'twin'+str(j)
  body=ET.SubElement(root.find('worldbody'),'body',name=n,pos=fmt([.45,.48-j*.1,h+H/2]))
  for g in (0,1):
   ET.SubElement(body,'geom',name=n+str(g),type='cylinder',size=fmt([w,H*.5]),group=str(g),contype=str(1-g),conaffinity=str(1-g),rgba=fmt([*col,1.]))
  ET.SubElement(body,'geom',name=n+'band',type='cylinder',pos=fmt([0,0,H*.25]),size=fmt([w+.0005,.003]),group='1',contype='0',conaffinity='0',rgba='.9 .85 .7 1')
 for el in root.iter('quality'):el.set('shadowsize','1024')
 edge=amplitude(15,L,'edge')*.001*r.uniform(.82,1.07)
 edged=[]
 for el in root.iter('geom'):
  if el.get('name') in ('table_collision','table_visual'):
   size=vec(el,'size');size[0]-=edge;el.set('size',fmt(size));edged.append(el.get('name'))
 e.env.reset_from_xml_string(ET.tostring(root,encoding='unicode'));e.env.deterministic_reset=False;setup(e,i,True)
 return dict(gap=gap,H=H,w=w,count=count,similarity=sim,edged=edged,edge=edge)
def place(m,d,i,b,meta,r):
 u=d.xpos[b].copy();h=tasks[i]['base'];P=d.cam_xpos[m.cam('agentview').id];direction=unit(P[:2]-u[:2])
 p=meta['gap']+.052+meta['w']
 # Keep an open approach sector, with a row of obstacles on the other side.
 for j in range(meta['count']):
  id=m.body('guard' if not j else 'twin'+str(j)).id
  ang=(j+1)//2*(-1 if j%2 else 1)*.91+r.uniform(-.05,.05)
  v=R.from_euler('z',ang).apply(np.r_[direction,0.])
  m.body_pos[id]=np.r_[u[:2]+v[:2]*p,h+meta['H']*.5]
 mj.mj_forward(m,d)
def exposure(e,S,i,q,r,t,a,ss,k,label):
 m,d=md(e);b,c,ref=q;h=tasks[i]['base']
 # Use raw ray rendering, query shadow coverage against the same light without casts.
 side=int(k%3==0);phi=.24*k
 t=t.copy();a=a.copy()
 for j in [1,2,3,4,5,6,8,9,10,11,12,13,14]:
  if (j in [1,2] and not side) or (j==4 and side):continue
  if j in (5,6,8,9,10,11,12) or r.random()<.5:
   t[j]=ss%4+1;a[j]=amplitude(j,t[j])*r.choice([-1,1])*r.uniform(.8,1.06)
 for j in range(23,35):t[j]=0
 t[19]=0
 x=S.sample(side,a,r,phi,b)
 before=S.m.light_active.copy();shadow=-1.
 if k%4==0:
  m.light_castshadow[:]=False;ctx=S.c
  mj.mjv_updateScene(m,d,ctx.vopt,ctx.pert,ctx.cam,mj.mjtCatBit.mjCAT_ALL,ctx.scn)
  # use same pose and intrinsic settings for the shadow pair, with external mounts neutral
  nom=a.copy();nom[1:6]=0.;nom[11]=0
  cast=S.sample(side,nom,r,phi,b);m.light_castshadow[:]=False
  mj.mjv_updateScene(m,d,ctx.vopt,ctx.pert,ctx.cam,mj.mjtCatBit.mjCAT_ALL,ctx.scn)
  z=np.empty_like(cast);mj.mjr_render(S.box,ctx.scn,ctx.con);mj.mjr_readPixels(z,None,S.box,ctx.con)
  shadow=((z.astype(float)-cast).mean(2)[24:104,24:104]>5).mean()*100
  x=cast;a=nom;t[1:6]=0;t[11]=0
 P,M,_=read(m,d);cam=camera(P,M,h,side);loc=d.xpos[b]
 im=electrons(x,a,r,phi,not side)
 y=[c,side,*proj(cam,ref),*proj(cam,loc),*(loc-ref),label,1.]
 S.ini.restore()
 return im,y,t,a,ss,[phi,shadow,int(before.sum()),max(.25,abs(a[6])*(.22 if side else .14)),(im==255).mean()*100]
