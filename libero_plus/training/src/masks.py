from variant import *
def masks(e,b):
 m,d=md(e);j=m.body('guard').id
 x=e.sim.render(128,128,camera_name='agentview',segmentation=True)
 ids=np.where((m.geom_bodyid==b)&(m.geom_group==1))[0]
 a=np.isin(x[:,:,1],ids);g=np.isin(x[:,:,1],np.where(m.geom_bodyid==j)[0])
 color=m.geom('guard1').rgba.copy();m.geom('guard1').rgba[3]=0
 y=e.sim.render(128,128,camera_name='agentview',segmentation=True)
 m.geom('guard1').rgba[:]=color
 target=np.isin(y[:,:,1],ids)
 return a,g,target
if __name__=='__main__':
 e=make(20,True,3);variant(e,20,2,37);m,d=md(e);b=queries(20,m)[0][0];settle(m,d)
 print(d.xpos[b],d.body('guard').xpos)
 print([int(mm.sum()) for mm in masks(e,b)])
 e.close()
