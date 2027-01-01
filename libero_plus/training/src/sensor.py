from domain import *
import cv2
cv2.setNumThreads(0)
yy,xx=(np.indices((128,128),dtype=np.float32)-63.5)/64
rr=xx**2+yy**2
def electrons(im,a,r,phase,near,previous=None):
 if not any(a[6:11]):return im
 x=im.astype(np.float32)
 if a[6]:
  k=a[6]*.01;u,v=xx,yy
  x=cv2.remap(x,64*(u+k*(u*rr+.15*(rr+2*u*u)))+63.5,64*(v+k*(v*rr+.3*u*v))+63.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
  x*=((1-abs(k)*2*rr)*(1-abs(k)*4*np.exp(-((xx-.35)**2+(yy+.2)**2)/.021)))[:,:,None]
  x=cv2.GaussianBlur(x,(9,9),max(.25,abs(k)*(14 if near else 22)))
 if a[9]:
  ev=a[9];gain=2**(ev*.82+np.sin(phase)*.17*ev)
  x*=np.array([2**(.17*ev),1.,2**(-.14*ev)],np.float32)*gain
 if a[8]:
  s=abs(a[8])*1.28
  x+=s*(np.sqrt(np.maximum(x,0)/160+.14)*r.standard_normal(x.shape,dtype=np.float32)+.24*np.sin(np.arange(128,dtype=np.float32)*2.7)[None,:,None])
  x[::max(3,round(140/s)),::13]=0
 x=np.clip(x,0,255).astype('uint8')
 if a[10]:
  k=abs(a[10])*.01;L=max(24,round(128*(1-k)));q=2**round(k*6)
  x=cv2.resize(cv2.resize(x,(L,L),interpolation=cv2.INTER_AREA),(128,128))
  x=cv2.imdecode(cv2.imencode('.jpg',x//q*q,[1,int(98-94*k)])[1],1)
  y=r.integers(0,115);j=r.integers(0,110);x[y:y+round(14*k),j:j+17]=0
 return x
class Sensor:
 def __init__(self,e):
  self.e=e;self.m,self.d=md(e);self.c=e.sim._render_context_offscreen
  self.c.gl_ctx.make_current()
  self.cam=self.c.cam;self.cam.type=mj.mjtCamera.mjCAMERA_FIXED
  self.box=mj.MjrRect(0,0,128,128);self.c.vopt.geomgroup[0]=0
  self.ini=Save(self.m,'light_pos light_dir light_diffuse light_ambient light_active light_castshadow mat_rgba mat_shininess mat_specular mat_reflectance')
 def sample(self,agent,a,r,phase,b):
  m,d,c=self.m,self.d,self.c
  self.ini.restore()
  j=m.cam('agentview' if agent else 'robot0_eye_in_hand').id
  cam=self.cam;cam.fixedcamid=j
  if a[11]:
   v=a[11]/80; P=m.light_pos;P[:]*=max(.3,1+.55*v);P[0,:2]+=2*v
   m.light_dir[0]=R.from_euler('y',a[11],degrees=True).apply([0,0,-1]);m.light_diffuse[:]*=2**(v*1.45)
   if r.random()<abs(v)*.6:m.light_active[-1]=0
  if a[12]:
   v=a[12]*.01;m.light_diffuse[:]*=np.array([1+v*.5,1,1-v*.55])*(1+v*.65*np.sin(phase))
   m.light_ambient[0]=abs(v)*.42;m.light_castshadow[0]=True
  for n,group in [(13, np.where(m.geom_bodyid<=1)[0]),(14,np.where(m.geom_bodyid==b)[0])]:
   if not a[n]:continue
   ids=m.geom_matid[group];ids=ids[ids>=0];k=a[n]*.01
   m.mat_rgba[ids,:3]*=np.clip(1+np.array([.53,.37,.25])*k,0,1.2)
   m.mat_specular[ids]=abs(k)*.81;m.mat_shininess[ids]=.5+.46*k
   if n==13:m.mat_reflectance[ids]=abs(k)*.15
  mj.mjv_updateScene(m,d,c.vopt,c.pert,cam,mj.mjtCatBit.mjCAT_ALL,c.scn)
  P=d.cam_xpos[j].copy();T=d.cam_xmat[j].reshape(3,3).copy()
  if agent:
   P+=T@np.array([a[1],a[1]*np.sin(phase),a[1]*np.cos(phase)])*.01
   if a[2]:
    A=R.from_euler('xyz',[0,a[2]*.32,a[2]],degrees=True).as_matrix()
    center=d.xpos[b];P=A@(P-center)+center;T=A@T@R.from_euler('xyz',[a[2]*.1,-a[2]*.16,a[2]*.4],degrees=True).as_matrix()
  elif a[4]:
   P+=T@np.array([a[4],a[4]*.5,-a[4]*.37])*.001
   T=T@R.from_rotvec(unit([1.,-.45,.21] if False else np.array([1.,-.45,.21]))*np.deg2rad(a[4]*1.1)).as_matrix()
  if a[5]:
   T=T@R.from_euler('xyz',np.array([np.sin(phase*4),int(phase>2.),.16*phase])*a[5],degrees=True).as_matrix()
  for view in c.scn.camera:
   view.pos[:]=P;view.forward[:]=-T[:,2];view.up[:]=T[:,1]
   if a[3]:
    f=a[3]*.01;h=view.frustum_top/(1+f);view.frustum_top=h*(1+.25*f);view.frustum_bottom=h*(-1+.25*f);view.frustum_center=h*f*.31
    view.frustum_width=h*(1+.29*f)
  im=np.empty((128,128,3),np.uint8)
  mj.mjr_render(self.box,c.scn,c.con);mj.mjr_readPixels(im,None,self.box,c.con)
  return im
