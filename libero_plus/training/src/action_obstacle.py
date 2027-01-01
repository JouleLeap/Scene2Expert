from physical import *
from vision_data import weak
import multiprocessing as mp
def read(m,d):
 return d.site('gripper0_grip_site').xpos.copy(),d.body('robot0_right_hand').xmat.reshape(3,3).copy(),d.qpos[7]-d.qpos[8]
from occlude import collect
from variant import variant
def parent(ph,i,ss,vis):
 seed(ss);r=np.random.default_rng(ss);e=ph.e;m,d=ph.m,ph.d
 ph.restore();setup(e,i,True)
 q=queries(i,m)[0];b,c,ref=q;kind=kinds[c];step=tasks[i]['steps'][0];h=tasks[i]['base']
 hard=int(i in weak or r.random()<.2)
 z,t=draw(r,[n for n in [15,16,19,20,21,22,23,24,25,26,27,28,29,30,32,33,34] if r.random()<(.49 if hard else .33)])
 angle,shift=change(m,d,i,r,q,z,t)
 t[19]=t[20]=0
 m.body('guard').pos[:]=[.5,.5,.2]
 a=ph.apply(b,r,z,t);settle(m,d)
 tier,oc,npix,H,dist=collect(e,i,b,c,ref,ss,a,t,vis)
 t[19]=t[20]=tier;a[19]=oc*100;a[20]=amplitude(20,tier)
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
 target=d.xpos[b]+o+np.r_[r.normal(size=2)*.019*oc,0.]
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
 snap=Snapshot(ph,r);saved=copy.deepcopy(queue)
 pos=d.xpos[b].copy();pre=read(m,d)
 variations=np.vstack([np.zeros((1,4)),r.normal(size=(15,4))*[.009,.009,.008,.14]])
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
 return dict(oc=oc,npix=npix,H=H,dist=dist,ss=ss,i=i,tiers=t,amp=a,x=snap.x,g=snap.g,history=np.pad(hist,((0,24-len(hist)),(0,0))),c=c,hard=hard,o=o,y=y,err=variations,path=np.array(traces,np.float32),out=np.array(outcomes),phase=phase)
def worker(i):
 ss=13000000+i*10000;seed(ss)
 e=make(i,True,i%6);variant(e,i,1+i%4,ss)
 ph=Physics(e)
 try:
  for j in range(6):
   vf=f'data/v4/{i:02}_{j:03}';af=f'data/a4/{i:02}_{j:03}'
   if os.path.exists(af+'.npz'):continue
   vis=[];st=time.time()
   rec=[parent(ph,i,ss+8*j+l,vis) for l in range(8)]
   x={k:np.stack([a[k] for a in rec]) for k in rec[0]}
   imgs,y,tt,aa,src,before,after=map(np.stack,zip(*vis))
   np.savez(vf+'.tmp.npz',im=imgs,y=y.astype('float32'),tiers=tt,amp=aa,ss=src,before=before,after=after)
   np.savez(af+'.tmp.npz',**x)
   for f in [vf,af]:os.replace(f+'.tmp.npz',f+'.npz')
   print(i,j,round(time.time()-st),x['oc'].round(2))
 finally:e.close()
if __name__=='__main__':
 for n in ('v4','a4'):os.makedirs('data/'+n,exist_ok=True)
 ids=list(map(int,sys.argv[1:])) or [1,2,3,4,5,6,7,8,9,13,14,15,16,17,18,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39]
 with mp.Pool(min(30,len(ids))) as p:p.map(worker,ids,chunksize=1)
