from base import *
import json
def one(i):
 e=make(i)
 m,d=md(e)
 for k in range(12):e.step([0.]*6+[-1])
 def rnd(x):return x.round(5).tolist()
 out={}
 for j in [1,11,15]+list(range(19,m.nbody)):
  gs=np.where((m.geom_bodyid==j)&(m.geom_group==0))[0]
  data=[]
  for g in gs:
   if m.geom_type[g]==7:
    a=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[a]:m.mesh_vertadr[a]+m.mesh_vertnum[a]]
   else:v=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*m.geom_size[g]
   vv=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
   data.append([m.geom(g).name,rnd(vv.min(0)),rnd(vv.max(0)),rnd(d.geom_xpos[g]),int(m.geom_type[g])])
  out[m.body(j).name]=[rnd(d.xpos[j]),rnd(d.xquat[j]),data]
 sites={m.site(j).name:[rnd(d.site_xpos[j]),rnd(m.site_size[j])] for j in range(m.nsite)}
 info=dict(b=out,s=sites,go=e.env.parsed_problem['goal_state'],init=e.env.parsed_problem['initial_state'],instruction=e.language_instruction,cam=rnd(d.cam_xpos[2]),joint={m.joint(j).name:[rnd(m.jnt_range[j]),float(d.qpos[m.jnt_qposadr[j]])] for j in range(9,m.njnt) if m.jnt_type[j]!=0})
 json.dump(info,open(f'survey/{i}.json','w'),indent=1)
 e.close()
if __name__=='__main__':
 import multiprocessing as mp
 with mp.Pool(16) as p:p.map(one,range(40))
