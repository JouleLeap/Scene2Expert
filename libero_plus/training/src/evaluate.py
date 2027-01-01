from base import *
import json,multiprocessing as mp,traceback
from deploy.policy import Policy
tasks=json.load(open('deploy/tasks.json'))
def seed(x):
 random.seed(x);np.random.seed(x)
def setup(e,i,semantic):
 e.env.reset();m,d=md(e)
 if not semantic or semantic>=4:return
 if i in (32,33,36,38,39):
  for _,n,k in json.load(open(f'survey/{i}.json'))['init'][:2] if i not in (33,36) else [json.load(open(f'survey/{i}.json'))['init'][1]]:
   v=d.joint(n+'_joint0').qpos
   v[:3]=d.site(k).xpos+np.r_[np.random.uniform(-.015,.015,2),-.017 if k.endswith('top_region') else .04]
   if k.endswith('top_region'):v[:2]+=[.01,.02]
  mj.mj_forward(m,d)
def roll(e,i,ss,render,sem,prefix):
 seed(ss);setup(e,i,sem);m,d=md(e);t=tasks[i];p=Policy(t['suite'],t['language'])
 obs=e.env._get_observations(force_update=True);trace=[];wins=[];hist=[];frames=[]
 b=[m.body(x[1]+'_'+str(1+int(i==3 and j==1))+'_main').id for j,x in enumerate(t['steps']) if x[0]=='move']
 if i==12:b=[m.body('plate_1_main').id]
 js=[m.jnt_qposadr[j] for j in range(9,m.njnt) if m.jnt_type[j]!=0]
 last=None;ext=0;contacts={};commands=[];changes={};advance=None;inp=None
 if sem in (2,3,5,6,7,8,9,10,11,12):
  from stress import Stress
  advance=Stress(e,i,ss,sem if sem<4 else sem-3);changes=advance.report;m,d=md(e);obs=e.env._get_observations(force_update=True)
 for l in range(650):
  ims=[e.sim.render(128,128,camera_name=c) for c in ('agentview','robot0_eye_in_hand')] if render else [None,None]
  proprio=[obs['robot0_'+c] for c in ('eef_pos','eef_quat','gripper_qpos')]
  if advance:ims,proprio=advance.measure(ims,proprio,l)
  act=p.step(*ims,*proprio)
  commands.append(act)
  if advance:act=advance.control(act,l,p.phase)
  if l==9:
   changes['pre_action_positions']=d.xpos[b].tolist()
   changes['initial_goal']=bool(e.check_success())
  if last!=p.phase:
   hist.append([l,p.phase,p.p.round(3).tolist(),round(p.width,4),d.xpos[b].round(4).tolist(),d.qpos[js].round(3).tolist()])
   last=p.phase
   if render:frames.append(ims)
  obs,r,w,info=e.step(act)
  trace.append(np.concatenate([*proprio,act,d.xpos[b].flatten(),d.qpos[js],[int(w),d.ncon]]))
  wins.append(bool(w))
  if l%3==0:
   for co in d.contact:
    a,bb=m.geom_bodyid[co.geom]
    if a>bb:a,bb=bb,a
    if (2<=a<=17 and bb>17) or (a<=1 and 2<=bb<=17):
     key=m.body(a).name+' '+m.body(bb).name
     v=contacts.setdefault(p.phase,{})
     v[key]=v.get(key,0)+1
  if p.done:
   ext+=1
   if ext>=20:break
 if i==9:
  from physical_book import book_state
  changes['book_state']=book_state(m,d)
 np.savez(prefix+'.npz',trace=trace,frames=frames,commands=commands)
 return dict(i=i,ss=ss,semantic=sem,steps=len(trace),any=any(wins),stable=ext==20 and all(wins[-20:]) and p.width>.05,last=wins[-1],hist=hist,pred=p.pred,events=p.events,contacts=contacts,changes=changes)
def worker(i):
 folder,N,start,vis,sem=sys.argv[1:6];render=int(vis);s=1000000000+int(start)*100000+i*1000;seed(s)
 if int(sem)>=4:
  os.environ["MUJOCO_EGL_DEVICE_ID"]=str(1+i%6)
  e=ControlEnv(bddl_file_name=files[i],hard_reset=True,has_offscreen_renderer=bool(render),use_camera_obs=False,render_gpu_device_id=i%8,ignore_done=True)
 else:e=make(i,bool(render),i%8)
 try:
  from physical import Physics
  ph=Physics(e)
  for j in range(int(N)):
   if int(sem)<4:ph.restore()
   prefix=f'runs/{folder}/{i}_{j}'
   if os.path.exists(prefix+'.json'):continue
   out=roll(e,i,s+j+1,render,int(sem),prefix)
   json.dump(out,open(prefix+'.json','w'));print(i,j,int(out['any']),int(out['stable']),out['steps'])
 finally:e.close()
if __name__=='__main__':
 os.makedirs('runs/'+sys.argv[1],exist_ok=True)
 ids=list(map(int,sys.argv[6:])) or list(range(40))
 with mp.Pool(min(int(os.getenv("NWORK","24")),len(ids))) as pool:pool.map(worker,ids,chunksize=1)
