from base import *
import json
def calibrate(i):
 e=make(i)
 m,d=md(e)
 tcp=d.site('gripper0_grip_site').xpos
 mat=d.body('robot0_right_hand').xmat.reshape(3,3)
 a,w=m.cam('agentview').id,m.cam('robot0_eye_in_hand').id
 def pose(T,p,j):return [(T.T@(d.cam_xpos[j]-p)).round(6).tolist(),(T.T@d.cam_xmat[j].reshape(3,3)).round(6).tolist(),float(m.cam_fovy[j])]
 print(i,pose(mat,tcp,w),pose(np.eye(3),0,a),tcp,mat.round(3))
 print(i,[(m.geom(j).name,m.geom_bodyid[j],m.geom_type[j],d.geom_xpos[j],m.geom_size[j],m.geom_group[j]) for j in range(12) if 'floor' in m.geom(j).name or 'table' in m.geom(j).name])
 e.close()
if __name__=='__main__':
 import multiprocessing as mp
 with mp.Pool(6) as p:p.map(calibrate,[0,4,9,10,20,30])
