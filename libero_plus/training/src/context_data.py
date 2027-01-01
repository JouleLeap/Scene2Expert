from sensor import *
from physical import names
import multiprocessing as mp
def work(k):
 i=k%40;K,N,start=map(int,sys.argv[1:4]);seed(start+k)
 e=make(i,True,k%6);m,d=md(e);S=Sensor(e);base=Save(m,names)
 h=tasks[i]['base'];b0=2 if h==.4368 else 1
 try:
  for j in range(K):
   path=f'data/context/{k:03}_{j:03}'
   if os.path.exists(path+'.npz'):continue
   st=time.time();ss=start+k*10000+j*1000;r=np.random.default_rng(ss);seed(ss)
   X=[];Y=[];C=[];T=[];A=[]
   for l in range(N):
    S.ini.restore();base.restore();setup(e,i,True)
    q=queries(i,m)[0];b,c,ref=q
    z,t=draw(r,[n for n in [15,16,20,21,22] if r.random()<( .84 if n==15 else .32)])
    if t[15] and r.random()<.5:t[15]=r.integers(3,5)
    Q=qmat(m.body_quat[b0]);angle,shift=change(m,d,i,r,q,z,t)
    rv=R.from_matrix(qmat(m.body_quat[b0])@Q.T).as_rotvec()
    settle(m,d,100)
    pt0=d.site('gripper0_grip_site').xpos.copy()
    prob=r.uniform(.04,.43)
    u,w=draw(r,[n for n in [1,2,3,4,5,6,8,9,10,11,12,13,14] if r.random()<prob])
    t+=w;z+=u
    a=np.array([amplitude(n,t[n])*z[n] if t[n] else 0. for n in range(35)])
    ims=[];pose=[]
    for v in range(2):
     if v or t[22]:
      pt=pt0+unit(r.normal(size=3))*a[22]*.01 if not v else np.array([-.077,.005,h+.352])+r.normal(size=3)*.008
      pt[2]=max(pt[2],h+.12)
      ik(m,d,pt,rot(r.uniform(-.06,.06) if v else np.deg2rad(amplitude(22,t[22],'pose')*z[22])))
     P=d.site('gripper0_grip_site').xpos.copy()
     M=d.body('robot0_right_hand').xmat
     pose.extend([*(P-[0,0,h]),*M])
     for ag in ([1,0] if not v else [0]):
      phase=1.0+2.35*v+r.uniform(-.23,.23)
      im=S.sample(ag,a,r,phase,b)
      ims.append(electrons(im,a,r,phase,not ag))
    X.append(ims);Y.append([*shift,*rv]);T.append(t);A.append(a);C.append([i,*pose])
   np.savez(path+'.tmp.npz',im=np.array(X),y=np.array(Y,'f'),tiers=T,amp=A,cond=np.array(C,'f'),ss=ss)
   os.replace(path+'.tmp.npz',path+'.npz')
   print(i,k,j,N,round(time.time()-st,2))
 finally:e.close()
if __name__=='__main__':
 os.makedirs('data/context',exist_ok=True)
 ids=list(map(int,sys.argv[4:])) or list(range(80))
 with mp.Pool(min(56,len(ids))) as pool:pool.map(work,ids,chunksize=1)
