from physical import *
from vision_data import weak
import multiprocessing as mp
def read(m,d):
 return d.site('gripper0_grip_site').xpos.copy(),d.body('robot0_right_hand').xmat.reshape(3,3).copy(),d.qpos[7]-d.qpos[8]
def parent(ph,i,ss,vis):
 seed(ss);r=np.random.default_rng(ss);e=ph.e;m,d=ph.m,ph.d
 ph.restore();setup(e,i,True)
 q=queries(i,m)[0];b,c,ref=q;kind=kinds[c];step=tasks[i]['steps'][0];h=tasks[i]['base']
 hard=int(i in weak or r.random()<.2)
 z,t=draw(r,[n for n in [15,16,19,20,21,22,23,24,25,26,27,28,29,30,32,33,34] if r.random()<(.49 if hard else .33)])
 angle,shift=change(m,d,i,r,q,z,t)
 t[31]=ss%4+1;z[31]=1
 a=ph.apply(b,r,z,t);settle(m,d)
 if step[0]=='move':
  o,y=grasp(kind,step[5]);o[2]-=z0[c];nq=-1
  if kind=='akita_black_bowl' and hard:
   theta=r.choice([-1,1])*r.uniform(-1.45,1.45);o=R.from_euler('z',theta).apply(o);y+=theta
  if kind=='moka_pot':o[2]+=r.uniform(-.04,.037)
 elif step[0]=='turn':o=np.array([-.004,0,.028]);y=0.;nq=m.jnt_qposadr[m.joint('flat_stove_1_button').id]
 elif step[0]=='open':
  nq=m.jnt_qposadr[m.joint('wooden_cabinet_1_'+step[2]+'_level').id];o=np.array([0,.102-d.qpos[nq],.11 if i==10 else .18]);y=0.
 else:o=np.array([.025,-.07,.007]);y=1.57;nq=-1
 if t[26] and step[0] not in ('open','turn'):t[26]=0
 if t[22]:
  d.qpos[7:9]=np.array([1,-1])*(.04-amplitude(22,t[22],'aperture')*.0005)
 target=d.xpos[b]+o
 if t[34]:target=target+np.r_[unit(r.normal(size=2))*.013*a[34],0]
 start=target+np.r_[r.normal(size=2)*.009,.038+abs(a[22])*.005]
 if step[0]=='open':start[1]+=.045
 ik(m,d,start,rot(y));d.qvel[:9]=0;mj.mj_forward(m,d)
 hist=[];queue=[]
 def servo(pt,ori,g,l,eff):
  p,T,w=measurement(*read(m,d),eff,r,l)
  cmd=np.r_[np.clip((pt-p)*24,-.69,.69),np.clip(R.from_matrix(rot(ori)@T.T).as_rotvec()*2,-.48,.48),g]
  u=chain(cmd,queue,eff,r,l)
  e.step(u)
  return np.r_[p,w,u,d.xpos[b],d.ncon,d.qpos[nq] if nq>=0 else 0]
 error=int(round(abs(a[33])))
 phase=int(r.integers(3,22));a0=np.zeros(35)
 for k in range(6+int(abs(a[22])*.41)):
  g=1 if t[33] and z[33]<0 and k>=6-error else -1
  hist.append(servo(target+[0,0,.016],y,g,k,a))
 if t[33] and z[33]<0:
  for k in range(5):hist.append(servo(target+[0,0,.024],y,-1,k,a))
 # physical camera history, with skew and a burst of lost frames
 camhist=[];lag=int(a[31])
 for hidx in range(22):
  P,T,width=read(m,d);who=hidx%2
  im=e.sim.render(128,128,camera_name=['robot0_eye_in_hand','agentview'][who]).copy()
  camhist.append((im,P,T,d.xpos[b].copy()))
  if hidx>=10:
   oldidx=hidx-lag-(hidx%3 if who else 0)
   if hidx%2!=oldidx%2:oldidx-=1
   oldidx=max(0,oldidx)
   oldim,op,ot,obj=camhist[oldidx]
   # do not count the same exposure twice
   if all(oldidx!=it[0] for it in seen):
    from deploy.camera import camera,proj
    C=camera(P,T,h,who)
    lab=[c,who,*proj(C,ref),*proj(C,d.xpos[b]),*(d.xpos[b]-ref),angle,1]
    vis.append((oldim,lab,t.copy(),a.copy(),ss,hidx,oldidx))
    seen.append((oldidx,who))
  else:seen=[]
  shift0=np.array([np.sin(.21*hidx),np.cos(.21*hidx),.5])*.021
  hist.append(servo(target+[0,0,.044]+shift0,y,-1,hidx,a))
 # Offline intervention. Estimate displacement in the stale tool frame,
 # then transform with the most recent encoder sample.
 lagged=camhist[-lag]
 newP,newT,_=read(m,d)
 delta=newP+newT@lagged[2].T@(lagged[3]-lagged[1])-d.xpos[b]
 target+=np.clip(delta,-.035,.035)
 snap=Snapshot(ph,r);saved=copy.deepcopy(queue)
 pos=d.xpos[b].copy();pre=read(m,d)
 variations=np.vstack([np.zeros((2,4)),r.normal(size=(14,4))*[.009,.009,.008,.14]])
 traces=[];outcomes=[];rng=copy.deepcopy(r.bit_generator.state)
 for j,w in enumerate(variations):
  snap.restore();queue=copy.deepcopy(saved);eff=a if j else a0
  pt=target+w[:3];ori=y+w[3]
  path=[];startclose=5
  if t[33] and j in (3,4,5):startclose+=error
  for l in range(25):
   dest=pt.copy();ot=ori;g=1 if l>=startclose else -1
   if t[33] and j in (6,7,8) and l>=22-error:g=-1
   if t[33] and j==9:g*=.3
   if j and t[32] and l==phase:
    if m.body_mass[b]>0:d.xfrc_applied[b,:3]=np.array([1,.5,.1])*a[32]*.001*m.body_mass[b]/.0025
    dest[:2]+=np.array([.36,-.75])*a[32]*.001
   if l>=15:
    if step[0]=='turn':ot+=1.24
    elif step[0]=='open':dest[1]+=.135
    elif step[0]=='push':dest[:2]+=[-.063,.15]
    else:dest[2]+=.086
   if step[0]=='push':g=1
   path.append(servo(dest,ot,g,l,eff))
   d.xfrc_applied[b]=0.
  delta=d.xpos[b]-pos
  score=float(delta[2]>.028)
  if nq>=0:score=float(d.qpos[nq]>.5 if step[0]=='turn' else d.qpos[nq]<-.08)
  if step[0]=='push':score=float(delta[1]>.04)
  traces.append(path);outcomes.append([score,*delta])
 return dict(ss=ss,i=i,tiers=t,amp=a,x=snap.x,g=snap.g,history=np.pad(hist,((0,48-len(hist)),(0,0))),c=c,hard=hard,o=o,y=y,err=variations,path=np.array(traces,np.float32),out=np.array(outcomes),phase=phase)
def worker(k):
 i=k%40;folder,K,N,start=sys.argv[1:5]
 seed(int(start)+k);e=make(i,True,i%8);ph=Physics(e)
 try:
  for j in range(int(K)):
   path=f'data/{folder}/{k:03}_{j:03}'
   if os.path.exists(path+'.npz'):continue
   st=time.time();ss=int(start)+k*10000+j*100
   vis=[]
   records=[parent(ph,i,ss+l,vis) for l in range(int(N))]
   x={key:np.stack([v[key] for v in records]) for key in records[0]}
   vpath=path.replace('/a3/','/v3/')
   images,labels,ts,amps,states,hi,oi=map(np.stack,zip(*vis))
   np.savez(vpath+'.tmp.npz',im=images,y=labels.astype(np.float32),tiers=ts,amp=amps,ss=states,tick=hi,old=oi)
   os.replace(vpath+'.tmp.npz',vpath+'.npz')
   np.savez(path+'.tmp.npz',**x);os.replace(path+'.tmp.npz',path+'.npz')
   print(i,j,len(records),round(time.time()-st,2),x['out'][:,:,0].mean())
 finally:e.close()
if __name__=='__main__':
 os.makedirs('data/v3',exist_ok=True)
 os.makedirs('data/'+sys.argv[1],exist_ok=True)
 ids=list(map(int,sys.argv[5:])) or list(range(40))
 with mp.Pool(min(20,len(ids))) as p:p.map(worker,ids,chunksize=1)
