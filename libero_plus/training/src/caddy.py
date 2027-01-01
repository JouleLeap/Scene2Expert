from sensor import *
from action_data import read
import multiprocessing as mp
def build(k):
 seed(145000000+k);i=9;e=make(i,True,k%6);S=Sensor(e);m,d=md(e);h=tasks[i]['base']
 try:
  for shard in range(8):
   path=f'data/caddy/{k:02}_{shard:02}'
   if os.path.exists(path+'.npz'):continue
   ss=145000000+k*10000+shard*500;r=np.random.default_rng(ss);seed(ss)
   X=[];Y=[];poses=[];A=[];T=[]
   for l in range(48):
    S.ini.restore();setup(e,i,True)
    settle(m,d,90)
    b=m.body('desk_caddy_1_main').id
    center=d.site('desk_caddy_1_back_contain_region').xpos.copy()
    robot=d.qpos[:9].copy()
    for v in range(8):
     d.qpos[:9]=robot
     pt=np.array([-.433,-.15,h+.322])+r.normal(size=3)*(.004 if v<4 else .019)
     ik(m,d,pt,rot(r.normal()*(.022 if v<4 else .095)))
     P,M,w=read(m,d)
     p=.06 if v<4 else .31
     z,t=draw(r,[n for n in (3,4,5,6,8,9,10,11,12,13,14) if r.random()<p])
     a=np.array([amplitude(j,t[j])*z[j] if t[j] else 0. for j in range(35)])
     im=electrons(S.sample(0,a,r,2.3+v*.31,b),a,r,2.3+v*.31,True)
     X.append(im);Y.append(center);poses.append(np.r_[P-[0,0,h],M.flatten()]);A.append(a);T.append(t)
   np.savez(path+'.tmp.npz',im=X,y=Y,pose=poses,amp=A,tiers=T,ss=ss)
   os.replace(path+'.tmp.npz',path+'.npz')
   print(k,shard)
 finally:e.close()
if __name__=='__main__':
 os.makedirs('data/caddy',exist_ok=True)
 with mp.Pool(24) as pool:pool.map(build,range(24))
