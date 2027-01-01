import json
from clutter import *
from repair_clutter import repair
import multiprocessing as mp
def build(i):
 seed(60000000+i)
 for L in range(1,5):
  fn=f'{i:02}_{L:03}.npz';out='data/a8/'+fn
  if os.path.exists(out):continue
  ss=60000000+i*100000+(L-1)*10000;seed(ss);st=time.time()
  e=make(i,True,i%6)
  try:
   meta=create(e,i,L,ss);ph=Physics(e);S=Sensor(e)
   m,d=md(e);rows=[];parents=[]
   for rep in range(12):
    sr=ss+rep*4+L-1
    def insert():
     q=queries(i,m)[int(i==0)];b,c,ref=q;r=np.random.default_rng(sr+606)
     place(m,d,i,b,meta,r)
     aa,gg,tg=masks(e,b);oc=100*(tg&gg).sum()/max(1,tg.sum());pixels=tg.sum()
     start=d.qpos.copy()
     for k in range(24):
      d.qpos[:]=start
      pt=d.xpos[b]+np.r_[r.normal(size=2)*.065,r.uniform(.146,.304)]
      ik(m,d,pt,rot(r.uniform(-.78,.78)))
      rows.append(exposure(e,S,i,q,r,tt,ac,sr,k,an))
     d.qpos[:]=start;mj.mj_forward(m,d)
     return oc,pixels
    def meter(a,t,angle):
     nonlocal ac,tt,an
     ac=a.copy();tt=t.copy();an=angle
     ac[20]=amplitude(20,L);tt[20]=L
     return insert()
    ac=tt=an=None
    x=repair(ph,i,sr,meter)
    x['tiers'][19:21]=L;x['amp'][19:21]=[x['oc'],amplitude(20,L)]
    parents.append(x)
   im,y,t,a,states,meas=map(np.stack,zip(*rows))
   np.savez('data/v8/part.tmp.'+fn,im=im,y=y.astype('f'),tiers=t,amp=a,ss=states,meta=meas,clutter=json.dumps(meta))
   np.savez('data/a8/part.tmp.'+fn,**{k:np.stack([x[k] for x in parents]) for k in parents[0]},clutter=json.dumps(meta))
   for n in ('v8','a8'):os.replace(f'data/{n}/part.tmp.'+fn,f'data/{n}/'+fn)
   print(i,L,round(time.time()-st,2))
  finally:e.close()
if __name__=='__main__':
 for n in ('a8','v8'):os.makedirs('data/'+n,exist_ok=True)
 ids=list(map(int,sys.argv[1:])) or [0,1,2,3,4,5,6,7,8,9,13,14,15,16,17,18,*range(20,40)]
 with mp.Pool(min(len(ids),36)) as p:p.map(build,ids,chunksize=1)
