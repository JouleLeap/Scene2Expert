"""Evaluate the controller in the native LIBERO-Plus simulator. See INSTALL.md."""
import argparse,os,sys,time,traceback,json,random,subprocess,collections
from pathlib import Path
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--libero-root',type=Path,required=True,help='LIBERO-Plus checkout with native assets')
parser.add_argument('--controller',type=Path,default=HERE/'controller',help='Controller source, task catalog and trained weights')
parser.add_argument('--suite',choices=['Spatial','Object','Goal','Long'])
parser.add_argument('--id',type=int,help='One-based variant number within --suite')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--devices',default='0',help='Comma-separated EGL device numbers')
parser.add_argument('--workers',type=int,default=1,help='Workers per device')
parser.add_argument('--child',type=int,help=argparse.SUPPRESS)
args=parser.parse_args()
if args.id is not None and not args.suite:parser.error('--id requires --suite')
devices=[int(x) for x in args.devices.split(',')]
if args.workers<1 or min(devices)<0 or len(set(devices))!=len(devices):parser.error('Use at least one worker and distinct nonnegative devices.')
ROOT=args.libero_root.resolve()
CODE=ROOT/'libero/libero'
BASE=args.output.resolve()
OUT=BASE/'episodes'
CONTROLLER=args.controller.resolve()
sys.path.insert(0,str(HERE/'controller'))
for k,v in dict(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',PYNPUT_BACKEND='dummy',CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONHASHSEED='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MAGICK_THREAD_LIMIT='1',PYTHONNOUSERSITE='1').items():os.environ[k]=v
KEY={'Object':'libero_object','Spatial':'libero_spatial','Goal':'libero_goal','Long':'libero_10'}
CAP=dict.fromkeys(KEY,600)
MAP={'Object':(0,4,8,1,5,9,2,6,3,7),'Spatial':tuple(range(10)),'Goal':(2,9,0,3,4,5,6,8,7,1),'Long':tuple(range(10))}
meta=json.loads((CODE/'benchmark/task_classification.json').read_text(encoding='utf-8'))
CASES=[(s,i) for s in ['Spatial','Object','Goal','Long'] for i in range(len(meta[KEY[s]]))]
random.Random(20270101).shuffle(CASES)
if args.suite:CASES=[(s,i) for s,i in CASES if s==args.suite]
if args.id is not None:CASES=[(s,i) for s,i in CASES if i+1==args.id]
if not CASES:parser.error('No such variant.')
workers=min(len(CASES),args.workers*len(devices))
SRC=json.loads((HERE/'controller'/'source.json').read_text(encoding='utf-8'))
from s2e_instruction import choose,instruction
WARM=10
SIZE=128
def atomic(f,x):
 tmp=f.with_suffix('.tmp')
 tmp.write_text(json.dumps(x,ensure_ascii=False,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a)))
 tmp.replace(f)
def plan_key(s,txt):
 try:return json.dumps(policy.parse(s,txt),sort_keys=True)
 except (KeyError,ValueError,IndexError,TypeError,AssertionError):return None
def bind(tag):
 global policy, ckeys
 sys.path.insert(0,str(CONTROLLER))
 import policy
 ckeys={s:{plan_key(s,x):j for j,x in enumerate(SRC[KEY[s]])} for s in KEY}
 for s,ref in ckeys.items():
  print('catalog',tag,s,len(ref),[j for j,x in enumerate(SRC[KEY[s]]) if plan_key(s,x)==None],flush=True)
def text_route(s,raw):
 clean=instruction(raw)
 for mode,t in (('raw',raw),('suffix',clean)):
  k=plan_key(s,t)
  if k is not None:return t,mode,ckeys[s].get(k)
 q=choose(KEY[s],raw)
 if q is None:return None,'unrouted',None
 j=MAP[s][q]
 if plan_key(s,SRC[KEY[s]][j]) is None:return None,'unrouted',None
 return SRC[KEY[s]][j],'rules',j
def rollout(tag,s,idx,gpu,bench,meta):
 begin=time.monotonic()
 out=OUT/tag/s/f'{idx+1:04d}.json'
 if out.exists():return
 task=bench.get_task(idx)
 raw=task.language
 text,mode,pred=text_route(s,raw)
 row=dict(tag=tag,suite=s,id=idx+1,task=task.name,instruction=raw,used=text,language=mode,pred=pred,category=meta[KEY[s]][idx]['category'],seed=0,initial=task.init_states_file,state_index=0,bddl=task.bddl_file,cap=CAP[s],warm=WARM,size=SIZE,gpu=gpu,status='ok',steps=0,success=False,retries=0)
 e=None
 try:
  np.random.seed(0);random.seed(0);torch.manual_seed(0)
  for attempt in range(3):
   try:
    e=OffScreenRenderEnv(bddl_file_name=str(CODE/'bddl_files'/task.problem_folder/task.bddl_file),camera_heights=SIZE,camera_widths=SIZE,hard_reset=True,render_gpu_device_id=gpu)
    break
   except Exception as exc:
    if type(exc).__name__!='RandomizationError' or attempt>=2:raise
    row['retries']+=1
  with torch.serialization.safe_globals([np.core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),np.core.multiarray.scalar]):
   initial=bench.get_task_init_states(idx)[0]
  e.seed(0);np.random.seed(0);random.seed(0)
  e.reset()
  obs=e.set_init_state(initial)
  row['renderer']=GL.glGetString(GL.GL_RENDERER).decode()
  pi=None if not text else policy.Policy(s,text)
  state=[];feedback=[];actions=[];stages=[];frames=[];ft=[];aims=[]
  done=False
  for t in range(-WARM,CAP[s]+1):
   p=np.array(obs['robot0_eef_pos'],float);q=np.array(obs['robot0_eef_quat'],float);gr=np.array(obs['robot0_gripper_qpos'],float)
   state.append(np.r_[p,q,gr])
   front=np.ascontiguousarray(obs['agentview_image']);wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'])
   if done or t in (-WARM,0,13,CAP[s]) or (t>0 and t%60==0):
    frames.append(np.stack([front,wrist]));ft.append(t)
   if done or t==CAP[s] or (t>=0 and pi is None):break
   aim=np.full(3,np.nan)
   if t<0:action=[0.,0.,0.,0.,0.,0.,-1.];stage='warm'
   else:
    action=pi.step(front,wrist,p,q,gr)
    stage='step'
    for field in ['phase','stage','mode','status']:
     v=getattr(pi,field,None)
     if isinstance(v,(str,int)):stage=str(v);break
    if isinstance(getattr(pi,'goal',None),np.ndarray) and pi.goal.shape==(3,):aim=pi.goal.copy()
   a=np.asarray(action,dtype=float)
   if a.shape!=(7,) or not np.isfinite(a).all() or np.abs(a).max()>1.000001:raise ValueError('invalid command '+str(a))
   actions.append(a);stages.append(stage);aims.append(aim)
   obs,r,done,_=e.step(a.tolist())
   feedback.append((float(r),float(done)))
   row['steps']=max(0,len(actions)-WARM)
  row.update(success=bool(done and pi is not None),stop='unrouted' if pi is None else 'environment' if done else 'horizon',
             frame_t=ft,pred=getattr(pi,"pred",[]),events=getattr(pi,"events",[]))
  np.savez(out.with_suffix('.npz'),initial=initial,proprio=state,action=actions,feedback=feedback,stage=stages,waypoint_after_step=aims,frame_t=ft,rgb=frames)
 except Exception:
  row.update(status='error',stop='exception',error=traceback.format_exc()); print(row['error'],flush=True)
 finally:
  if e is not None:e.close()
 row['seconds']=round(time.monotonic()-begin,3)
 if row['status']=='error':
  atomic(BASE/'errors'/f'{tag}-{s}-{idx+1}-{time.time_ns()}.json',row);raise RuntimeError(row['error'])
 atomic(out,row)
 print(tag,s,idx+1,mode,row['success'],row['steps'],row['seconds'],flush=True)
def worker(tag,gpu,ix,total):
 global np,torch,OffScreenRenderEnv,GL
 os.environ.update(MUJOCO_EGL_DEVICE_ID=str(gpu),CUDA_VISIBLE_DEVICES=str(gpu),LIBERO_CONFIG_PATH=str(BASE/'config'))
 sys.path.insert(0,str(ROOT))
 import numpy as np,torch,cv2
 torch.set_num_threads(1); torch.set_num_interop_threads(1);cv2.setNumThreads(1)
 from libero.libero import benchmark
 from libero.libero.envs import OffScreenRenderEnv
 from OpenGL import GL
 bind(tag)
 meta=json.load(open(CODE/'benchmark/task_classification.json'))
 cache={}
 for s,idx in CASES[ix::total]:
  if (OUT/tag/s/f'{idx+1:04d}.json').exists():continue
  if s not in cache:cache[s]=benchmark.get_benchmark_dict()[KEY[s]]()
  try:rollout(tag,s,idx,gpu,cache[s],meta)
  except Exception:traceback.print_exc()
def launch():
    for d in [BASE/'logs',BASE/'errors',BASE/'datasets',BASE/'config']+[OUT/'policy'/s for s in KEY]:
        d.mkdir(exist_ok=True,parents=True)
    atomic(BASE/'config/config.yaml',dict(benchmark_root=str(CODE),bddl_files=str(CODE/'bddl_files'),assets=str(CODE/'assets'),datasets=str(BASE/'datasets'),init_states=str(CODE/'init_files')))
    atomic(BASE/'protocol.json',dict(root=str(ROOT),controller=str(CONTROLLER),size=SIZE,seed=0,state_index=0,warm=WARM,limit=CAP,devices=devices,workers=workers,ordering_seed=20270101,success='native done'))
    active=[];codes=[]
    try:
        for i in range(workers):
            with (BASE/'logs'/f'worker_{i:03d}.log').open('ab') as log:
                active.append(subprocess.Popen([sys.executable,'-Bu',__file__,*sys.argv[1:],'--child',str(i)],stdout=log,stderr=subprocess.STDOUT))
            time.sleep(.8)
        while active:
            codes.extend(p.returncode for p in active if p.poll() is not None)
            active=[p for p in active if p.returncode is None]
            print('Workers remaining',len(active),flush=True)
            if active:time.sleep(3)
    finally:
        for p in active:
            if p.poll() is None:p.terminate()
        for p in active:p.wait()
    scores=[]
    for s,i in CASES:
        path=OUT/'policy'/s/f'{i+1:04d}.json'
        if path.exists():scores.append(json.loads(path.read_text())['success'])
    print('Successes',sum(scores),'completed',len(scores),'requested',len(CASES))
    if len(scores)!=len(CASES) or any(codes):
        raise SystemExit('Incomplete run. Check logs and errors, then resume with the same command.')
if __name__=='__main__':
    if args.child is None:launch()
    else:worker('policy',devices[args.child%len(devices)],args.child,workers)
