if not __package__:
 import os,sys
 path_here=os.path.dirname(os.path.abspath(__file__))
 if path_here not in sys.path:sys.path.insert(0,path_here)
try:
 from .predict import localize,judge,station,extension,compartment,refine
except ImportError:
 from predict import localize,judge,station,extension,compartment,refine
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
  self.Q=np.eye(3);self.shift=np.zeros(3)
  self.azimuth=0.
  self.scan=None;self.reliability=0.;self.angle=0.
  self.lag=0;self.buf=[];self.last=[];self.tick=0;self.noise=0.
  self.plan=parse(suite,instruction); self.base=self.plan['base'];self.gen=self.run()
  self.cfg=dict(pre=True,grab=.82,tilt=0.,ry=.84,rz=.021,rx=-.004,ky=1.605,kx=.003,kdy=.001,lean=0.,px=-.55,py=.006,pel=-.028,wx=.24,wy=-.216,wz=.378,my=-.056,mz=.067,entry=.25,dy=-.041,dz=.25,by=.113,bz=.103,sx=.55);self.phase='start';self.done=False;self.events=[];self.pred=[];self.views=[];self.rec=[]
 def step(self,agent_rgb,wrist_rgb,eef_pos,eef_quat,gripper_qpos):
  self.a=agent_rgb;self.w=wrist_rgb;self.p=np.asarray(eef_pos)-[0,0,self.base];self.mat=R.from_quat(eef_quat).as_matrix()
  self.p=self.Q.T@(self.p-self.shift);self.mat=self.Q.T@self.mat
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
   return np.clip(np.r_[self.Q@cmd[:3],self.Q@cmd[3:6],cmd[6]],-1.,1.)
  except StopIteration:self.done=True;self.phase='end';return np.array([0.]*6+[-1.])
 def go(self,phase,p,g=-1,y=0,v=.9,tol=.004,limit=45,hold=0):
  if phase=='inspect' and (self.lag or self.noise>.0002):hold=max(12,hold);limit=max(13,limit)
  self.phase=phase;self.goal=np.array(p);target=rot(y) if np.isscalar(y) else y
  for i in range(limit):
   d=self.goal-self.p;r=R.from_matrix(target@self.mat.T).as_rotvec()
   dynamic=self.lag>0 or self.noise>.00018
   if dynamic:
    if i>=hold and i>=4 and np.linalg.norm(d)<max(tol+.003,self.noise*3.7) and np.linalg.norm(r)<.066+self.noise*5:break
    if i>=max(hold,11 if self.plan['suite']=='Long' else 16) and len(self.buf)>6:
     slow=np.linalg.norm(np.mean(self.buf[-3:],0)-np.mean(self.buf[-6:-3],0))<max(.0025,self.noise*2.5)
     if slow and np.linalg.norm(d)<.017 and np.linalg.norm(r)<.12:break
   elif i>=hold and np.linalg.norm(d)<max(tol,self.noise*2.8) and np.linalg.norm(r)<.045+self.noise*6:break
   if dynamic and self.noise>.00035 and i>4 and len(self.buf)>=3:
    d+=.48*(self.p-np.mean(self.buf[-3:],axis=0))
   if self.lag and self.last:
    past=np.array(self.last[-self.lag:])
    d=d-.012*past[:,:3].sum(0)
    r=r-.102*past[:,3:6].sum(0)
   gain=23/(1+.095*self.lag)
   yield np.r_[np.clip(d*gain,-v,v),np.clip(r*2,-.65,.65),g]
 def run(self):
  for _ in range(10):yield np.array([0.]*6+[-1])
  if self.a is not None and self.w is not None:
   init=[self.a,self.w];features=[self.base,*self.p,*self.mat.flatten()]
   raw=station(ROOT,'trigger',init,features)
   self.pred.append(['trigger',raw.round(5).tolist()])
   if raw[6]>-2.5 or abs(raw[2])>.008:
    survey=[-.077,.005,.352]
    yield from self.go('survey',survey,hold=4,limit=33)
    yield from self.go('inspect',survey,hold=9,limit=10)
    chk=station(ROOT,'frame',init+[self.w],features+[*self.p,*self.mat.flatten()])
    self.pred.append(['station',chk.round(5).tolist()])
    if chk[6]>-3.5 or abs(chk[2])>.008:
     self.shift=np.clip(chk[:3],[-.092,-.092,-.053],[.092,.092,.053])
     rv=chk[3:6]*[.89,.89,1.]
     self.Q=R.from_rotvec(rv).as_matrix()
     self.p=self.Q.T@(self.p-self.shift);self.mat=self.Q.T@self.mat
     self.last=[];self.views=[]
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
  if self.w is not None:
   yield from go('inspect',[x,y,.19],hold=5,limit=6)
   if extension(self,0,ROOT)>.73:return
  yield from go('knob',[x,y,.033],v=.65)
  yield from go('pinch',[x,y,.033],1,hold=9,limit=10)
  yield from go('twist',[x,y,.033],1,1.32,limit=22)
  yield from go('unpinch',[x,y,.038],-1,1.32,limit=9,hold=8)
  yield from go('rise',[x,y,.21],-1,1.32)
 def open(self,c,level):
  go=self.go;x,y=c;z=.116 if level=='middle' else .186
  offset=0.
  if self.w is not None:
   yield from go('check_slide',[0,-.1,.318],limit=27)
   yield from go('inspect',[0,-.1,.318],hold=7,limit=8)
   opening=extension(self,1 if level=='middle' else 2,ROOT)
   if opening>.92:return
   if opening>.15:offset=opening*.16
  if level in ('middle','top'):
   M=R.from_euler('x',self.cfg.get('rxo',-1.45)).as_matrix()@rot(0.)
   yield from go('approach',[x,.027,.214] if level=='top' else [x,.08,.235],-1,M)
   yield from go('down',[x,-.05+offset,z],-1,M,.6)
   yield from go('handle',[x,y+.101+offset,z],-1,M,.48,limit=25)
   yield from go('squeeze',[x,y+.101+offset,z],1,M,limit=10,hold=10)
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
  if n=='black_book':o[2]=.122
  if n=='milk':o[2]=.09;y=1.55
  plate=k.startswith('plate')
  drop=np.array(drop,dtype=float)
  if n=='black_book' and self.w is not None:
   here=[-.433,-.15,.322]
   yield from go('find_caddy',here)
   yield from go('inspect',here,hold=9,limit=10)
   drop[:2]=compartment(self,ROOT)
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
   if cfg.get('pre',True):o[:]=[0,.042,.026];y=0.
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
   # Off-centre predictions include larger reprojection and off-axis calibration errors.
   # Move the camera over the candidate and observe new rays at a different range.
   evidence=self.pred[-1][-1] if self.pred and self.pred[-1][0]==n else 1.
   shifted=np.linalg.norm(p[:2]-pick[:2])>.036 or abs(p[2]-pick[2])>.018
   if not trial and self.w is not None and (shifted or evidence<.66) and self.plan['suite']!='Long' and k!='wooden_cabinet_1_top_region' and pick[2]<.12:
    center=[*p[:2],high+.036]
    yield from go('center',center,limit=23)
    yield from go('inspect',center,hold=10,limit=11)
    estimate=self.locate(n,p)
    if np.linalg.norm(estimate[:2]-p[:2])<.046 or evidence<.52:
     p=.37*p+.63*estimate
    if abs(p[2])>.017 and not np.allclose(self.shift,0):p[2]*=.52
   alpha=self.azimuth
   if self.plan['suite']=='Object' and not alpha and .17<abs(self.angle)<1.54:alpha=self.angle
   if n in ('milk','orange_juice','butter','chocolate_pudding','cream_cheese','ketchup','salad_dressing','bbq_sauce','moka_pot','black_book','white_yellow_mug','porcelain_mug'):
    if trial:
     o,y=original[0].copy(),original[1]
    else:original=(o.copy(),y)
    if alpha:
     o=R.from_euler('z',alpha).apply(o)
     y=y+alpha
     if y>1.76:y-=np.pi
     if y< -1.56:y+=np.pi
   if n in ('alphabet_soup','tomato_sauce') and p[2]<-.04 and not trial and self.w is not None:
    # Reacquire over a wider field when the local estimate is below the supporting plane.
    anchor=[-.14,.016,.338]
    yield from go('wide',anchor,-1)
    yield from go('inspect',anchor,hold=9,limit=10)
    p=self.locate(n,np.array([-.11,.013,0.]))
    p[2]=max(-.012,p[2])
   if 'basket' in k and not trial and (np.linalg.norm(p[:2]-pick[:2])>.033 or abs(p[2])>.015):
    Q=np.array([0.,.26,0.])
    yield from go('check_bin',[0.,.26,.255],-1)
    yield from go('inspect',[0.,.26,.255],-1,limit=9,hold=9)
    binp=self.locate('basket',Q)
    drop[:2]+=np.clip(binp[:2]-Q[:2],-.105,.105)
    yield from go('return',[*p[:2],high],-1)
   if ('basket' in k or plate) and not trial:drop[2]+=p[2]-pick[2]
   if self.plan['suite']=='Long' and n in ('cream_cheese','butter') and not alpha:
    if n=='butter':
     o[1]=.004;y=R.from_euler('x',-.10).as_matrix()@rot(0.)
    else:
     o[0]=.012;y=R.from_euler('y',.15).as_matrix()@rot(0.)
   a=p+o
   if 'top_region' in reg and n=='akita_black_bowl':
    yaw=cfg.get('ry',.65)
    y=R.from_euler('y',cfg.get('tilt',-.055)).as_matrix()@rot(yaw)
    high=cfg.get('h32',.267)
   yield from go('align',[a[0],a[1],high],-1,y)
   risky=self.lag or self.noise>.00015 or shifted or evidence<.84 or np.linalg.norm(self.shift)>.008 or trial
   if risky and self.w is not None and n!='black_book' and k!='wooden_cabinet_1_top_region' and self.tick<508:
    # Wrist servo in the measured tool frame. Correct only what a close image resolves.
    stage=a+np.array([0.,0.,.074])
    yield from go('servo',stage,-1,y,.77,limit=23)
    yield from go('inspect',stage,-1,y,hold=9,limit=10)
    delta=refine(self,n,p,o,ROOT)
    scale=.83 if trial else .72
    delta[2]*=.82 if abs(p[2]-pick[2])>.01 else .53
    p=p+delta*scale
    a=p+o
   yield from go('descend',a,-1,y,.75,.003)
   if (self.lag or self.noise>.0002) and self.plan['suite']!='Long':
    yield from go('damp',a,-1,y,.24,.002,limit=6,hold=6)
   self.rec=[]
   linger=8 if self.lag or self.noise>.00014 or self.plan['suite']=='Object' else 0
   yield from go('close',a,1,y,.2,limit=15+linger,hold=14+linger)
   yield from go('test',a+[0,0,.067],1,y,.5,limit=25,hold=7)
   ok=judge(n,self.rec,o,ROOT) if os.path.isfile(os.path.join(ROOT,'judge.pt')) else .5
   self.pred.append(['lift',ok])
   width=np.median([x[1] for x in self.rec[-4:]])
   if n in ('butter','cream_cheese') and width<.028 and ok<.15:
    if not trial:
     yield from go('recover',[*a[:2],high],-1,y)
     continue
   # Empty or nearly empty dynamic closures need a fresh attempt.
   noisy=self.noise>.00018 or self.lag>0
   if width>.003 and (ok>.18 or width>.006) and not (not trial and noisy and ok<.1 and width<max(.011,4*self.noise)):break
   if trial and (ok>.38 or width>.0045):break
   if trial:
    yield from go('withdraw',[*a[:2],high],-1,y)
    self.events.append('abandoned grasp')
    return
   yield from go('recover',[*a[:2],high],-1,y)
  if n in ('butter','cream_cheese') and self.plan['suite']=='Long':y=0.
  end=np.array(drop)+o
  if k=='wooden_cabinet_1_top_region':end[1]+=.013
  if k=='white_cabinet_1_bottom_region':
   end[:]=[0,cfg.get('by',.11),cfg.get('bz',.118)]
  if 'wine_rack' in k:
   end[0]-=.06;end[1]=cfg.get('wy',-.201);end[2]=cfg.get('wz',.38)
  if n=='milk':end[2]=.247+p[2]-pick[2]
  if n=='black_book':end[2]=.246
  travel=max(.238+o[2],end[2]+.072,a[2]+.11)
  if k=='wooden_cabinet_1_top_region':travel=cfg.get('dzup',.314)
  if 'top_region' in reg and n=='akita_black_bowl':travel=.277
  yield from go('lift',[*a[:2],travel],1,y,.48 if k=='wooden_cabinet_1_top_region' else .7)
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
  if n=='black_book':
   y=R.from_euler('xy',[cfg.get('lean',-.10),cfg.get('bank',0.)]).as_matrix()@rot(y)
   end[2]=cfg.get('booklevel',.246)
   yield from go('guide',[*end[:2],.307],1,y,v=.54)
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
