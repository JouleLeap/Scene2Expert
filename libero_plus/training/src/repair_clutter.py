from action_data import *
import pickle
def repair(ph,i,ss,meter):
 seed(ss);r=np.random.default_rng(ss);e=ph.e;m,d=ph.m,ph.d
 ph.restore();setup(e,i,True)
 b,c,ref=queries(i,m)[int(i==0)];kind=kinds[c];step=tasks[i]["steps"][int(i==0)]
 z,t=draw(r,[j for j in [15,16,20,22,23,24,25,27,28,29,30,32,33,34] if j in (23,24,27,30,32,33,34) or r.random()<.5])
 angle,shift=change(m,d,i,r,(b,c,ref),z,t)
 a=ph.apply(b,r,z,t)
 # material payload on upper part of package, with new centroid and principal moments
 mass=m.body_mass[b];extra=mass*abs(a[23])*.01*.4
 off=np.array([.009,-.005,.017])*np.sign(a[23])
 m.body_ipos[b]+=off*extra/(mass+extra)
 m.body_inertia[b]+=extra*(.00035+mass/(mass+extra)*(off@off-off**2))
 m.body_mass[b]+=extra
 settle(m,d)
 oc,pixels=meter(a,t,angle);settle(m,d,40)
 o,y=grasp(kind,step[5]);o[2]-=z0[c]
 if kind=='akita_black_bowl':
  theta=r.uniform(-1.4,1.4);o=R.from_euler('z',theta).apply(o);y+=theta
 elif kind in ['butter','cream_cheese','chocolate_pudding','milk','orange_juice','bbq_sauce','ketchup','salad_dressing']:
  y=(y+np.deg2rad(angle)+np.pi*.5)%np.pi-np.pi*.5
 target=d.xpos[b]+o
 start=target+np.r_[r.normal(size=2)*.009,.063+abs(a[22])*.004]
 ik(m,d,start,rot(y));d.qvel[:9]=0;mj.mj_forward(m,d)
 queue=[];hist=[];l0=0
 def act(pt,y,g,eff,l,impulse=False):
  P,T,w=measurement(*read(m,d),eff,r,l)
  cmd=np.r_[np.clip((pt-P)*23,-.54,.54),np.clip(R.from_matrix(rot(y)@T.T).as_rotvec()*2,-.58,.58),g]
  u=chain(cmd,queue,eff,r,l)
  if impulse:
   d.xfrc_applied[b,:3]=np.array([.65,.65,-.38])*eff[32]*.4*m.body_mass[b]
  e.step(u);d.xfrc_applied[b,:]=0
  return np.r_[P,w,u,d.xpos[b],d.ncon,0.]
 # Genuine poor attempt, early or late closure, disturbed lift, release and reobservation
 err=abs(int(round(a[33])))
 miss=unit(r.normal(size=2))*.018*a[34]
 pos=d.xpos[b].copy()
 for l in range(48):
  g=1 if 10+round(a[33])<=l<31 else -1
  h=0. if l<20 else .068 if l<40 else .04
  pt=target+np.r_[miss,h]
  hist.append(act(pt,y,g,a,l,l==26))
 old=d.xpos[b].copy()
 # recenter using perturbed localization after first attempt
 target=old+o+np.r_[r.normal(size=2)*.004,r.normal()*.003]
 for k in range(9):hist.append(act(target+[0,0,.009],y,-1,a,k+48))
 snap=Snapshot(ph,r);saved=copy.deepcopy(queue);origin=d.xpos[b].copy()
 control=pickle.dumps([snap.rs,snap.c,snap.clock,saved])
 variations=np.vstack([np.zeros((1,4)),r.normal(size=(15,4))*[.009,.009,.007,.14]])
 paths=[];outs=[];phase=r.integers(7,37)
 for j,var in enumerate(variations):
  snap.restore();queue=copy.deepcopy(saved);eff=a if j else np.zeros(35)
  path=[]
  for l in range(42):
   point=target+var[:3]
   g=1 if l>=4 else -1
   if l>=25:point+=np.array([0.,0.,.067])
   if l>=35:point+=np.array([.034,.033,.021])
   if j in (3,4) and l<4+err:g=-1
   if j in (5,6) and l>=38-err:g=-1
   if j==8:g*=.3
   path.append(act(point,y+var[3],g,eff,l,l==phase))
  delta=d.xpos[b]-origin
  paths.append(path);outs.append([float(delta[2]>.033),*delta])
 return dict(oc=oc,npix=pixels,ss=ss,i=i,tiers=t,amp=a,x=snap.x,g=snap.g,control=control,history=hist,c=c,hard=1,o=o,y=y,err=variations,path=np.array(paths,'f'),out=np.array(outs),phase=phase,added=extra,prefix=old-pos)
def gen(k):
 ids=[i for i,t in enumerate(tasks) if t["steps"][int(i==0)][0]=='move'];i=ids[k%len(ids)]
 seed(44000000+k);e=make(i);ph=Physics(e)
 try:
  for j in range(4):
   stem=f'data/a7/{k:03}_{j:03}'
   if os.path.exists(stem+'.npz'):continue
   st=time.time();x=[repair(ph,i,44000000+k*10000+j*100+l) for l in range(6)]
   np.savez(stem+'.tmp.npz',**{s:np.stack([v[s] for v in x]) for s in x[0]})
   os.replace(stem+'.tmp.npz',stem+'.npz');print(i,j,round(time.time()-st,3))
 finally:e.close()
if __name__=='__main__':
 os.makedirs('data/a7',exist_ok=True)
 with mp.Pool(64) as pool:pool.map(gen,range(72),chunksize=1)
