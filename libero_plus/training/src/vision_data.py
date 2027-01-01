from sensor import *
import multiprocessing as mp
weak=[1,2,3,5,7,8,9,10,11,12,17,26,30,32,33,37,39]
def batch(e,S,i,idx,N,seed0):
 m,d=md(e);qs=queries(i,m);h=tasks[i]['base']
 r=np.random.default_rng(seed0);seed(seed0)
 ims=np.empty((N,128,128,3),'uint8');labels=[];factors=[];amps=[];extra=[]
 base=Save(m,'body_pos body_quat geom_pos geom_quat site_pos site_quat')
 l=0
 while l<N:
  S.ini.restore();base.restore();setup(e,i,True)
  q=qs[r.integers(len(qs)) if r.random()<.52 else 0];b,c,ref=q
  hard=int(i in weak and r.random()<.68)
  ids=[j for j in [15,16,19,20,21] if r.random()<(.46 if hard else .28)]
  z,tiers=draw(r,ids);angle,shift=change(m,d,i,r,q,z,tiers)
  settle(m,d);initial=d.qpos[:9].copy()
  target=d.xpos[b].copy()
  for v in range(min(N-l,24)):
   ag=int(r.random()<.23)
   p=.33 if r.random()<.7 else .07
   ids=[j for j in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,22,31] if (j!=4 or not ag) and (j not in (1,2) or ag) and r.random()<p]
   u,t=draw(r,ids);u+=z;t+=tiers
   a=np.array([amplitude(j,t[j])*u[j] if t[j] else 0. for j in range(35)])
   yaw=r.uniform(-.19,.19) if r.random()<.82 else r.uniform(-1.55,1.55)
   d.qpos[:9]=initial
   pt=target.copy() if np.linalg.norm(target-ref)<.18 and r.random()<.6 else ref.copy()
   pt[:2]+=r.normal(size=2)*(.043 if hard else .03)
   pt[2]=ref[2]-z0[c]+r.uniform(.13,.29)
   d.qpos[7:9]=np.array([1,-1])*(.04-r.random()*.033 if t[22] else .0398)
   if ag:pt=.5*pt+.5*d.body('gripper0_eef').xpos
   if t[22]:
    pt+=unit(r.normal(size=3))*a[22]*.01;pt[2]=max(h+.104,pt[2]);yaw+=np.deg2rad(amplitude(22,t[22],'pose')*u[22])
   ik(m,d,pt,rot(yaw))
   if t[31] or t[7]:
    vel=unit(r.normal(size=7))*r.uniform(.4,1.75)
    old=d.qpos[:7].copy();delay=round(abs(a[31])) if t[31] else 0
    d.qpos[:7]=np.clip(old-.05*vel*(delay+abs(a[7])),m.jnt_range[:7,0],m.jnt_range[:7,1]);mj.mj_fwdPosition(m,d)
    if t[7]:early=S.sample(ag,a,r,v*.26,b)
    d.qpos[:7]=np.clip(old-.05*vel*delay,m.jnt_range[:7,0],m.jnt_range[:7,1]);mj.mj_fwdPosition(m,d)
   im=S.sample(ag,a,r,v*.26,b)
   if t[7]:
    w=(yy[:,:,None]+1)*.35+.15
    im=(early*w+im*(1-w)).astype('uint8')
   if t[31] or t[7]:d.qpos[:7]=old;mj.mj_fwdPosition(m,d)
   im=electrons(im,a,r,v*.26,not ag)
   P=d.site('gripper0_grip_site').xpos.copy();T=d.body('robot0_right_hand').xmat.reshape(3,3)
   cam=camera(P,T,h,ag)
   prior=ref.copy()
   if hard and r.random()<.45:prior[:2]+=r.normal(size=2)*.036
   true=proj(cam,target);est=proj(cam,prior)
   ims[l]=im;labels.append([c,ag,*est,*true,*(target-ref),angle+amplitude(15,t[15],'yaw')*u[15],hard])
   factors.append(t);amps.append(a);extra.append([*P,*T.flatten(),*ref,*target,*shift])
   l+=1
 base.restore()
 return dict(im=ims,y=np.array(labels,np.float32),tiers=np.array(factors),amp=np.array(amps,np.float32),meta=np.array(extra,np.float32))
def worker(i):
 folder,K,N,start=sys.argv[1:5]
 e=make(i,True,i%8);m,d=md(e)
 S=Sensor(e)
 try:
  for j in range(int(K)):
   path=f'data/{folder}/{i:02}_{j:03}'
   if os.path.exists(path+'.npz'):continue
   st=time.time();ss=int(start)+i*10000+j
   x=batch(e,S,i,j,int(N),ss)
   np.savez(path+'.tmp.npz',**x,seed=ss)
   os.replace(path+'.tmp.npz',path+'.npz')
   print(i,j,len(x['im']),round(time.time()-st,2),np.mean(x['im'][0]).round(2))
 finally:e.close()
if __name__=='__main__':
 os.makedirs('data/'+sys.argv[1],exist_ok=True)
 ids=list(map(int,sys.argv[5:])) or list(range(40))
 with mp.Pool(min(40,len(ids))) as p:p.map(worker,ids,chunksize=1)
