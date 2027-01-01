import json
from variant import *
from vision_data import *
from action_data import parent,Physics
def skin(e,i,r,L):
 m,d=md(e);b=queries(i,m)[0][0]
 ctx=e.sim._render_context_offscreen;ctx.gl_ctx.make_current()
 info={}
 for n,mask in [(13,m.geom_bodyid<=1),(14,m.geom_bodyid==b)]:
  mats=set(m.geom_matid[mask]);ids=set(int(m.mat_texid[j,1]) for j in mats if j>=0)
  for idx in ids:
   if idx<0 or m.tex_type[idx]==2:continue
   H,W=m.tex_height[idx],m.tex_width[idx];N=m.tex_nchannel[idx];adr=m.tex_adr[idx]
   tex=m.tex_data[adr:adr+H*W*N].reshape(H,W,N)
   frac=amplitude(n,L)*.01
   w=max(1,int(W*frac));rows=np.arange(H,dtype='float32')[:,None];cols=np.arange(w,dtype='float32')[None,:]
   freq=amplitude(13,L,'frequency');pat=np.cos(6.28*freq*cols/W)*np.sin(6.28*freq*rows/H)
   if n==13:
    if r.random()<.35:pat[:]=0
    if L>=3:pat+=r.normal(size=(H,w)).astype('float32')*.4
    for c in range(3):tex[:,:w,c]=np.clip(r.uniform(86,172)+pat*frac*100,0,255)
   else:
    for c in range(3):
     tex[:,:w,c]=np.clip(tex[:,:w,c].astype('float32')*(1+pat*.18)+r.uniform(2,13)*pat,0,255)
    tex[H//3:H//3+max(1,H//22),:w//2,:3]=[170,125,80]
   mj.mjr_uploadTexture(m,ctx.con,idx);info[n]=100*w/W
 return info
def one(i):
 for L in (1,2,3,4):
  ss=8000000+10000*i+1000*L;r=np.random.default_rng(ss);seed(ss)
  vf=f'data/v2/{i:02}_{L:03}';af=f'data/a2/{i:02}_{L:03}'
  if os.path.exists(af+'.npz') and os.path.exists(vf+'.npz'):continue
  e=make(i,True,i%8)
  try:
   start=time.time();var=variant(e,i,L,ss);m,d=md(e)
   if not os.path.exists(vf+'.npz'):
    info=skin(e,i,r,L);S=Sensor(e)
    x=batch(e,S,i,L,2304,ss+77)
    for n,amp in [(17,var['size']),(18,var['support'])]:
     if n==18 and not any(any(q in k for q in ('basket','plate','cabinet','stove','rack','caddy','microwave')) for k in var['mods']):continue
     x['tiers'][:,n]=L;x['amp'][:,n]=amp
    np.savez(vf+'.tmp.npz',**x,seed=ss,variant=json.dumps(var),skin=json.dumps(info))
    os.replace(vf+'.tmp.npz',vf+'.npz')
   print('v',i,L,round(time.time()-start))
   if not os.path.exists(af+'.npz'):
    ph=Physics(e);records=[parent(ph,i,ss+l) for l in range(16)]
    x={key:np.stack([v[key] for v in records]) for key in records[0]}
    for n,amp in [(17,var['size']),(18,var['support'])]:
     x['tiers'][:,n]=L;x['amp'][:,n]=amp
    np.savez(af+'.tmp.npz',**x,variant=json.dumps(var))
    os.replace(af+'.tmp.npz',af+'.npz')
   print('a',i,L,round(time.time()-start))
  except Exception:
   import traceback;traceback.print_exc();return
  finally:e.close()
if __name__=='__main__':
 for n in ['a2','v2']:os.makedirs('data/'+n,exist_ok=True)
 ids=list(map(int,sys.argv[1:])) or [0,1,2,3,4,5,6,7,8,9,13,14,16,17,18,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39]
 with mp.Pool(len(ids)) as p:p.map(one,ids,chunksize=1)
