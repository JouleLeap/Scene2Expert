try:
 from .predict import localize,judge
except ImportError:
 from predict import localize,judge
import os,json,numpy as np
from scipy.spatial.transform import Rotation as R
ROOT=os.path.dirname(os.path.abspath(__file__))
def norm(x):return ' '.join(str(x).strip(' .').lower().replace('_',' ').split())
def parse(suite,instruction):
 for t in json.load(open(os.path.join(ROOT,'tasks.json'))):
  if norm(suite)==norm(t['suite']) and norm(instruction) in [norm(t['language']),norm(t['bddl'])]:return t
 raise ValueError('unsupported LIBERO instruction')
heights=dict(alphabet_soup=.043,tomato_sauce=.043,milk=.073,orange_juice=.073,ketchup=.071,bbq_sauce=.052,salad_dressing=.074,butter=.006,cream_cheese=.006,chocolate_pudding=.011,akita_black_bowl=.025,porcelain_mug=.077,white_yellow_mug=.075,wine_bottle=.088,moka_pot=.087,black_book=.104)
def rot(y):return R.from_euler('z',y).as_matrix()@np.diag([1.,-1.,-1.])
def grasp(n,reg):
 y=0.;o=np.array([0.,0.,heights[n]])
 if n=='akita_black_bowl':
  o[1]=-.045 if any(x in reg for x in ('between','stove','next_to_box','top_side')) else .045
  if 'top_region' in reg:y=-.46;o[:2]=[.021,.04]
 if 'mug' in n:y=1.57;o[0]=-.043;o[1]=.018 if n=='white_yellow_mug' else -.015
 if 'bottom' in reg:o[1]=-.045
 if 'next_to_box' in reg:o[1]=.044
 if 'top_region' in reg and n=='akita_black_bowl':o=np.array([-.04,.018,.026]);y=1.12
 if n=='wine_bottle':o[2]=.124
 if n=='moka_pot':o[:]=[0,-.074,.11]
 if n in ('bbq_sauce','salad_dressing','ketchup','moka_pot'):y=1.57
 if n=='black_book':y=-.17;o[0]=-.012
 return o,y
class Policy:
 def __init__(self,suite,instruction):
  self.scan=None;self.reliability=0.;self.angle=0.
  self.lag=0;self.buf=[];self.last=[];self.tick=0;self.noise=0.
  self.plan=parse(suite,instruction); self.base=self.plan['base'];self.gen=self.run()
  self.cfg=dict(pre=True,grab=.82,tilt=0.,ry=.84,rz=.021,rx=-.004,ky=1.72,kx=-.01,kdy=-.01,px=-.55,py=.006,pel=-.028,wx=.38,wy=-.216,wz=.387,my=-.056,mz=.067,entry=.25,dy=-.041,dz=.25,by=.113,bz=.103,sx=.55);self.phase='start';self.done=False;self.events=[];self.pred=[];self.views=[];self.rec=[]
 def step(self,agent_rgb,wrist_rgb,eef_pos,eef_quat,gripper_qpos):
  self.a=agent_rgb;self.w=wrist_rgb;self.p=np.asarray(eef_pos)-[0,0,self.base];self.mat=R.from_quat(eef_quat).as_matrix()
  self.width=float(gripper_qpos[0]-gripper_qpos[1])
  self.views=(self.views+[(self.w,self.p,self.mat)])[-6:];self.rec.append((self.p,self.width))
  self.tick+=1
  self.buf=(self.buf+[self.p])[-12:]
  if self.tick==10:
   self.noise=min(.009,float(np.mean(np.std(self.buf[3:],axis=0))))
  if self.tick==20:
   # Identify the response delay from the first excitation.
   q=np.array(self.buf)
   speed=np.linalg.norm(q[3:]-q[2],axis=1)
   inds=np.where(speed>max(.003,self.noise*4))[0]
   if len(inds):self.lag=min(4,int(inds[0]))
   self.pred.append(['onset',self.lag,round(self.noise,5)])
  try:
   cmd=np.clip(next(self.gen),-1.,1.)
   self.last=(self.last+[cmd])[-6:]
   return cmd
  except StopIteration:self.done=True;self.phase='end';return np.array([0.]*6+[-1.])
 def go(self,phase,p,g=-1,y=0,v=.9,tol=.004,limit=45,hold=0):
  self.phase=phase;self.goal=np.array(p);target=rot(y) if np.isscalar(y) else y
  for i in range(limit):
   d=self.goal-self.p;r=R.from_matrix(target@self.mat.T).as_rotvec()
   if i>=hold and np.linalg.norm(d)<max(tol,self.noise*2.8) and np.linalg.norm(r)<.045+self.noise*6:break
   if self.lag and self.last:
    past=np.array(self.last[-self.lag:])
    d=d-.011*past[:,:3].sum(0)
    r=r-.102*past[:,3:6].sum(0)
   gain=23/(1+.06*self.lag)
   yield np.r_[np.clip(d*gain,-v,v),np.clip(r*2,-.65,.65),g]
 def run(self):
  for _ in range(10):yield np.array([0.]*6+[-1])
  steps=self.plan['steps']
  if steps[0][0]=='open' and steps[0][2]=='top' and self.cfg.get('pre',True):
   # free space for the drawer before pulling
   x,y=self.cfg.get('stagex',-.133),self.cfg.get('stagey',.021)
   yield from self.move('akita_black_bowl',[-.09,0,0],'staging',[x,y,.004],'table')
   steps[1][2]=[x,y,0]
  for step in steps:
   yield from getattr(self,step[0])(*step[1:])
   self.events.append(step[0])
 def turn(self,c):
  go=self.go;x,y=c;x-=.004
  yield from go('above',[x,y,.19])
  yield from go('knob',[x,y,.033],v=.65)
  yield from go('pinch',[x,y,.033],1,hold=9,limit=10)
  yield from go('twist',[x,y,.033],1,1.32,limit=22)
  yield from go('unpinch',[x,y,.038],-1,1.32,limit=9,hold=8)
  yield from go('rise',[x,y,.21],-1,1.32)
 def open(self,c,level):
  go=self.go;x,y=c;z=.116 if level=='middle' else .186
  if level in ('middle','top'):
   M=R.from_euler('x',self.cfg.get('rxo',-1.45)).as_matrix()@rot(0.)
   yield from go('approach',[x,.027,.214] if level=='top' else [x,.08,.235],-1,M)
   yield from go('down',[x,-.05,z],-1,M,.6)
   yield from go('handle',[x,y+.101,z],-1,M,.48,limit=25)
   yield from go('squeeze',[x,y+.101,z],1,M,limit=10,hold=10)
   yield from go('pull',[x,y+.278,z],1,M,v=.55,limit=32)
   yield from go('letgo',[x,y+.266,z],-1,M,limit=9,hold=9)
   if level=='top':
    yield from go('back',[x,.077,z],-1,M,limit=10)
    yield from go('unwind',[self.cfg.get('uw',-.138),.069,.224],-1,R.from_euler('x',-.88).as_matrix()@rot(0.),limit=24)
    yield from go('rise',[-.138,.066,.281])
   else:
    yield from go('back',[x,.144,z],-1,M,limit=16)
    yield from go('rise',[x,.165,.245])
   return
 def push(self,c,end):
  x,y=c;go=self.go
  yield from go('above',[x,y,.18],1,1.57)
  if self.w is not None:x,y=self.locate('plate',np.array([x,y,0]))[:2]
  M=R.from_euler('x',self.cfg.get('px',-.52)).as_matrix()@rot(1.57)
  yield from go('push_start',[x+.015,y-.078,.012],1,M,.61,limit=36)
  yield from go('push',[x+self.cfg.get('py',.012),.061,.011],1,M,.32,limit=38)
  yield from go('push2',[self.cfg.get('pel',-.011),.158,.011],1,M,.32,limit=36)
  yield from go('rise',[0,.126,.16],-1,1.57)
 def close_drawer(self):
  M=R.from_euler('x',self.cfg.get('sx',.64)).as_matrix()@rot(1.57)
  yield from self.go('shut_start',[0,-.014,.046],1,M)
  yield from self.go('shut',[0,.199,.046],1,M,v=.55)
  yield from self.go('back',[0,-.03,.06])
 def close_door(self):
  yield from self.go('push_handle',[-.035,.135,.075],1,1.57)
  yield from self.go('push_handle',[-.035,.277,.077],1,1.57,.47,limit=30)
  yield from self.go('back',[-.035,.022,.115],1,1.57)
  for p in [[-.35,-.005,.27],[-.35,.00,.106],[-.17,-.002,.106],[-.034,.029,.106],[.012,.105,.106],[.025,.225,.106],[.025,.255,.106],[.03,.084,.12]]:
   yield from self.go('shut',p,1,v=.7,limit=24)
  yield from self.go('seal',[.005,.27,.086],1,1.57,v=.54,limit=30,hold=22)
  yield from self.go('clear',[.005,.06,.1],-1,1.57)
 def locate(self,n,p):
  if self.w is not None and os.path.isfile(os.path.join(ROOT,'v0.pt')):return localize(self,n,np.array(p),ROOT)
  return np.array(p)
 def move(self,n,pick,k,drop,reg):
  go=self.go;o,y=grasp(n,reg);p=np.array(pick);cfg=self.cfg
  plate=k.startswith('plate')
  drop=np.array(drop,dtype=float)
  if plate and self.w is not None:
   A=[*drop[:2],.245]
   yield from go('survey',A)
   yield from go('inspect',A,limit=6,hold=6)
   shift=self.locate('plate',drop*[1,1,0])-drop*[1,1,0]
   drop+=np.clip(shift,[-.09,-.09,-.035],[.09,.09,.035])
   if pick[2]>.12:yield from go('bypass',[-.09,0,.345])
  if n=='akita_black_bowl' and 'top_side' in reg:o[1]=.044
  if n=='akita_black_bowl' and 'ramekin_1' in reg:drop[0]+=.012
  if n=='akita_black_bowl' and 'top_region' in reg:
   y=cfg.get('ry',1.12);o[:]=[-.043*np.sin(y),.043*np.cos(y),cfg.get('rz',.026)]
   drop[:2]+=[cfg.get('rx',-.011),0]
  if 'microwave' in k:
   if self.cfg.get('prop',True):
    yield from go('prop_above',[.046,.132,.275],1)
    yield from go('prop_start',[.046,.132,.143],1)
    yield from go('prop_open',[-.181,.112,.138],1,v=.72,limit=32)
    yield from go('prop_return',[.037,.051,.162],1)
   o[:]=[0.,cfg.get('my',-.061),cfg.get('mz',.075)]
   y=1.57
  if n=='wine_bottle' and 'rack' in k:o[2]=cfg.get('wine',.123)
  if 'bottom_region' in k:
   o[:]=[0,-.045,.024]
  if 'bottom_region' in k:o[:]=[.044,0,.025];y=1.57
  if k=='wooden_cabinet_1_top_region':
   if cfg.get('pre',True):o[:2]=[0,.044];y=0.
   else:
    y=cfg.get('grab',.85);o[:2]=[-.044*np.sin(y),.044*np.cos(y)]
    p[1]+=.006
  for trial in range(2):
   high=max(.305 if 'cabinet' in k and 'region' in k else .21,p[2]+.16,o[2]+.13)
   watch=[p[0],p[1],high]
   if 'top_region' in reg and n=='akita_black_bowl':
    high=cfg.get('h32',.267)
    watch=[.007,p[1]+.04,high]
   if (self.plan['suite']=='Object' or trial) and self.w is not None:
    alt=[watch[0]-.065,watch[1]+.047,watch[2]+.072]
    yield from go('survey',alt,-1,0,tol=.007,limit=31)
    yield from go('settle',alt,-1,0,hold=6,limit=7)
    self.scan=self.views[-1]
   yield from go('observe',watch,-1,0)
   yield from go('inspect',watch,-1,0,hold=8,limit=9)
   if k!='wooden_cabinet_1_top_region':p=self.locate(n,p)
   elif cfg.get('pre',True):p=.7*p+.3*self.locate(n,p)
   alpha=self.angle
   if self.plan['suite']=='Object' and abs(alpha)>.17 and n in ('butter','chocolate_pudding','cream_cheese','bbq_sauce','salad_dressing','ketchup','milk','orange_juice'):
    y=grasp(n,reg)[1]+alpha
    if y>1.67:y-=np.pi
   if 'basket' in k and not trial and (np.linalg.norm(p[:2]-pick[:2])>.033 or abs(p[2])>.015):
    Q=np.array([0.,.26,0.])
    yield from go('check_bin',[0.,.26,.255],-1)
    yield from go('inspect',[0.,.26,.255],-1,limit=9,hold=9)
    binp=self.locate('basket',Q)
    drop[:2]+=np.clip(binp[:2]-Q[:2],-.105,.105)
    yield from go('return',[*p[:2],high],-1)
   if ('basket' in k or plate) and not trial:drop[2]+=p[2]-pick[2]
   a=p+o
   if 'top_region' in reg and n=='akita_black_bowl':
    yaw=cfg.get('ry',.65)
    y=R.from_euler('y',cfg.get('tilt',-.055)).as_matrix()@rot(yaw)
    high=cfg.get('h32',.267)
   yield from go('align',[a[0],a[1],high],-1,y)
   yield from go('descend',a,-1,y,.75,.003)
   self.rec=[]
   linger=8 if self.lag or self.noise>.00014 or self.plan['suite']=='Object' else 0
   yield from go('close',a,1,y,.2,limit=15+linger,hold=14+linger)
   yield from go('test',a+[0,0,.067],1,y,.5,limit=25)
   ok=judge(n,self.rec,o,ROOT) if os.path.isfile(os.path.join(ROOT,'judge.pt')) else .5
   self.pred.append(['lift',ok])
   if self.width>.003 and (ok>.18 or self.width>.006):break
   if trial and ok>.45:break
   yield from go('recover',[*a[:2],high],-1,y)
  end=np.array(drop)+o
  if k=='wooden_cabinet_1_top_region':end[1]+=.013
  if k=='white_cabinet_1_bottom_region':
   end[:]=[0,cfg.get('by',.11),cfg.get('bz',.118)]
  if 'wine_rack' in k:
   end[0]-=.06;end[1]=cfg.get('wy',-.201);end[2]=cfg.get('wz',.38)
  if n=='black_book':end[2]=cfg.get('bz',.241)
  travel=max(.238+o[2],end[2]+.072,a[2]+.11)
  if k=='wooden_cabinet_1_top_region':travel=cfg.get('dzup',.314)
  if 'top_region' in reg and n=='akita_black_bowl':travel=.277
  yield from go('lift',[*a[:2],travel],1,y,.7)
  if 'basket' in k:
   travel=max(.212+o[2],end[2]+.04)
  if n=='black_book':
   y=cfg.get('ky',1.57);end[:2]=drop[:2]+np.array([cfg.get('kx',.012),cfg.get('kdy',0.)])
  if k=='white_cabinet_1_bottom_region':
   y=0.
   yield from go('reorient',[.007,-.019,travel],1,y)
  if k=='wooden_cabinet_1_top_region':
   y=0.
   end[0]=.028
   yield from go('reorient',[-.036,.058,travel],1,y)
  if 'microwave' not in k:
   if n=='akita_black_bowl' and pick[2]>.13:
    yield from go('clear',[-.08,0,travel],1,y)
    travel=.205
    if 'top_region' in reg:
     y=0.;end[0]=drop[0];end[1]=drop[1]+.043
     yield from go('straight',[-.07,.055,.274],1,y)
   if 'wine_rack' in k and cfg.get('lay',False):
    y=R.from_euler('x',1.02).as_matrix()@rot(0.)
    yield from go('angle',[-.305,-.202,.387],1,y)
   yield from go('carry',[*end[:2],travel],1,y,.77)
  if k=='microwave_1_heating_region':
   end=np.array([-.035,cfg.get('entry',.242),cfg.get('mz',.075)+.051])
   yield from go('entry',[-.035,.083,end[2]],1,y)
   yield from go('entry',[-.035,.187,end[2]],1,y)
  if 'wine_rack' in k:
   y=R.from_euler('x',cfg.get('wx',.26)).as_matrix()@rot(0.)
   if cfg.get('lay',False):
    end[1]=-.18-o[2]*np.sin(cfg['wx']);end[2]=.251+o[2]*np.cos(cfg['wx'])+.023
  if 'top_region' in k and 'cabinet' in k:
   end[1]=cfg.get('dy',-.048);end[2]=cfg.get('dz',.263)
  if 'ramekin_1' in reg:end[0]+=.002
  yield from go('place',end,1,y,.57,limit=32)
  yield from go('release',end,-1,y,.3,limit=10,hold=9)
  if 'microwave' in k:
   yield from go('back',[-.035,.11,.156],-1,y)
   yield from go('above',[-.08,.075,.31],-1,y)
   return
  if 'wine_rack' in k and cfg.get('lay',False):
   yield from go('retreat',end+[0,.11,.11],-1,y)
   return
  yield from go('retreat',[*end[:2],travel],-1,y,.72)
