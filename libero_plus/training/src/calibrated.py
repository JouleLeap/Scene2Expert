from variant import *
from sensor import Sensor,electrons
import json
def recompile(e,i,L,s):
 r=np.random.default_rng(s);m,d=md(e)
 b,c,ref=queries(i,m)[0];obj=m.body(b).name
 root=ET.fromstring(e.env.model.get_xml())
 shape=amplitude(17,L)*r.uniform(.84,1.07)
 length=amplitude(18,L)*r.uniform(.81,1.03)*r.choice([-1.,1.])
 dz=length*.00116;dy=length*.0009
 changed=0;support=0;edge=0
 for body in root.iter('body'):
  n=body.get('name','')
  if n==obj and i not in (10,11):
   # A shaped pair of small elastomer ribs on the two grasp surfaces.
   if c==10:y=.044;z=.024;x=.008
   elif c==13:y=.025;z=.118;x=.009
   else:y=.020;z=0;x=.015
   for direction in [-1,1]:
    for g in [0,1]:
     ET.SubElement(body,'geom',name=f'griprib{g}_{direction}',type='box',size=fmt([x,y*shape*.005,.004]),pos=fmt([0,direction*y,z]),rgba='.22 .19 .14 1',density=str(170*(1-g)),group=str(g),contype=str(1-g),conaffinity=str(1-g))
  if n.startswith('wooden_cabinet_1_cabinet_'):
   # Translate handle visual and physical members together. Raise the entire drawer and its floor.
   handle=False
   for el in body.findall('geom'):
    if 'handle_vis' in el.get('mesh',''):handle=True
    v=vec(el,'pos',v=0.)
    v[2]+=dz
    if handle:v[1]+=dy;changed+=1
    el.set('pos',fmt(v))
   for el in body.findall('site'):
    v=vec(el,'pos',v=0.);v[2]+=dz;el.set('pos',fmt(v))
   support+=1
 # Keep cabinets assembled. Lower and upper neighbours are shifted together.
 for el in root.iter('quality'):el.set('shadowsize','512')
 for el in root.iter('geom'):
  if el.get('name')=='table_collision':edge=vec(el,'size')[0]
 anchor=ET.SubElement(root.find('worldbody'),'body',name='passage',pos='.44 .36 1.02')
 for g in [0,1]:ET.SubElement(anchor,'geom',name='post'+str(g),type='cylinder',size='.023 .125',rgba='.67 .42 .16 1',group=str(g),contype=str(1-g),conaffinity=str(1-g))
 e.env.reset_from_xml_string(ET.tostring(root,encoding='unicode'));e.env.deterministic_reset=False;setup(e,i,True)
 return dict(shape=shape,dy=dy,dz=dz,changed=changed,support=support,edge=edge)
def pattern(e,L,s):
 r=np.random.default_rng(s);m,d=md(e)
 ctx=e.sim._render_context_offscreen;ctx.gl_ctx.make_current()
 ids={int(m.mat_texid[mid,1]) for g,mid in enumerate(m.geom_matid) if mid>=0 and ('wall' in m.geom(g).name or 'table' in m.geom(g).name)}
 freq=amplitude(13,L,'frequency')*r.uniform(.91,1.07)
 pct=amplitude(13,L);contrast=r.uniform(.11,.26)*L;meters=[]
 for u in ids:
  if u<0 or m.tex_type[u]==2:continue
  w,h,g,off=int(m.tex_width[u]),int(m.tex_height[u]),int(m.tex_nchannel[u]),int(m.tex_adr[u])
  a=m.tex_data[off:off+h*w*g].reshape(h,w,g);n=max(1,round(w*pct*.01))
  py,px=np.ogrid[:h,:n]
  tex=np.sin(2*np.pi*freq*px/w)*np.cos(2*np.pi*freq*py/h)
  if L>=3:tex+=r.standard_normal((h,n),dtype=np.float32)*.3
  a[:,:n,:3]=np.clip(128*(1+tex*contrast),0,255).astype('uint8')[:,:,None]
  mj.mjr_uploadTexture(m,ctx.con,u)
  meters.append([n*100/w,a[:,:n,:3].std()/128*100,freq])
 return np.mean(meters,0) if meters else [-1,-1,-1]
def arrange(m,d,i,r,b,t,a,meta,L,rep):
 # Record group displacement, counter-placements and distance to a real surface edge.
 o={m.jnt_bodyid[j]:d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j]+7] for j in range(9,m.njnt) if m.jnt_type[j]==0}
 flag=rep%2;move=0.;edge=0.;jn=0.;order=0.;gap=0.
 if i in (10,11):
  j=m.joint('wooden_cabinet_1_'+('top' if i==11 else 'middle')+'_level').id
  jn=amplitude(21,L)*.0016*r.uniform(.82,1.02);d.qpos[m.jnt_qposadr[j]]=-jn
  t[21]=L;a[21]=jn/.0016;t[16]=0;t[20]=0
 elif b in o:
  t[16]=L
  shift=unit(r.normal(size=2))*r.uniform(.8,1.02)*.08*amplitude(16,L)
  cluster=[v for n,v in o.items() if n!=b and not m.body(n).name.startswith('plate')]
  o[b][:2]+=shift;move=np.linalg.norm(shift)
  if flag and cluster:
   for v in cluster:v[:2]+=shift
  if rep%3==0 and cluster:
   v=cluster[0];old=v[:2].copy();v[:2]=o[b][:2];o[b][:2]=old;order=1.
  if rep%4==3 and meta['edge']>.2:
   edge=.04+.18*(1-amplitude(20,L)*.01)
   o[b][0]=-meta['edge']+edge
  a[16]=move/.08
  gap=.09*(1-amplitude(20,L)*.01)
  m.body('passage').pos[:]=np.r_[o[b][:2]+[.078+gap,0],1.025]
  t[20]=L;a[20]=amplitude(20,L)
 mj.mj_forward(m,d)
 return [flag,move,edge,order,gap,jn]
def views(e,S,b,c,ref,a,t,i,ss,vis,L):
 m,d=md(e);r=np.random.default_rng(ss+331)
 start=d.qpos.copy();target=d.xpos[b].copy()
 for k in range(28):
  d.qpos[:]=start
  P=target+np.r_[r.normal(size=2)*.06,r.uniform(.166,.312)]
  u=a.copy();tt=t.copy();tt[23:]=0
  for j in (3,4,6,8,9,10,11,12):
   if r.random()<.33:tt[j]=L;u[j]=amplitude(j,L)*r.uniform(.8,1.)*r.choice([-1,1])
  ag=int(k%3==0)
  if ag:u[4]=0.;tt[4]=0
  ik(m,d,P,rot(r.normal()*.23))
  cam=camera(d.site('gripper0_grip_site').xpos,d.body('robot0_right_hand').xmat.reshape(3,3),.9,ag)
  im=electrons(S.sample(ag,u,r,k*.24,b),u,r,k*.24,not ag)
  lab=[c,ag,*proj(cam,ref),*proj(cam,target),*(target-ref),0.,1.]
  vis.append((im,lab,tt,u,ss,float(np.linalg.norm(d.qpos[:7]-start[:7]))))
 d.qpos[:]=start;S.ini.restore();mj.mj_forward(m,d)
def impact(m,d,b):
 if m.body_jntnum[b]!=1 or m.jnt_type[m.body_jntadr[b]]!=0:return [-1.,-1.,-1.]
 j=m.body_jntadr[b];ad=m.jnt_qposadr[j];u=m.jnt_dofadr[j]+2
 d.qpos[ad+2]+=.024
 speeds=[];touch=-1
 for k in range(145):
  d.ctrl[:7]=d.qfrc_bias[:7]-6*d.qvel[:7];d.ctrl[7:9]=[.04,-.04]
  mj.mj_step(m,d);speeds.append(d.qvel[u])
  if touch<0 and d.qvel[u]<-.02:
   for c in d.contact:
    if b in m.geom_bodyid[c.geom]:touch=k;break
 if touch<1:return [-1.,-1.,-1.]
 vmin=-min(speeds[:touch]);vmax=max(0,max(speeds[touch:touch+20]))
 if vmin<.02:return [-1.,-1.,-1.]
 return [vmin,vmax,vmax/vmin]
