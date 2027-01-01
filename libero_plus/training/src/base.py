import os,glob,numpy as np,random,time,mujoco as mj,sys
from scipy.spatial.transform import Rotation as R
from libero.libero.envs.env_wrapper import ControlEnv
files=sorted(glob.glob('/opt/source/libero/libero/bddl_files/*/*.bddl'))
def make(i,render=False,g=0):
 if render:os.environ["MUJOCO_EGL_DEVICE_ID"]=str(1+g%6)
 e=ControlEnv(bddl_file_name=files[i],hard_reset=False,has_offscreen_renderer=render, use_camera_obs=False,render_gpu_device_id=g,ignore_done=True)
 e.env.reset()
 return e
def md(e): return e.sim.model._model,e.sim.data._data
if __name__=='__main__':
 i=int(sys.argv[1])
 t=time.time();e=make(i,True); print('init',time.time()-t)
 m,d=md(e);print(m.ngeom,m.ncam,m.nlight,m.opt.timestep)
 for j in range(m.nbody):print(j,m.body(j).name,d.xpos[j].round(4), d.xquat[j].round(3),m.body_mass[j].round(3))
 for j in range(m.ncam):print(j,m.cam(j).name,d.cam_xpos[j],d.cam_xmat[j].round(2),m.cam_fovy[j])
 for j in range(m.nsite):print(j,m.site(j).name,d.site_xpos[j].round(4),m.site_size[j].round(3))
 for j in range(m.njnt):print(j,m.joint(j).name,m.jnt_range[j],d.qpos[m.jnt_qposadr[j]])
 print(e.env._get_observations()['robot0_eef_quat'])
 for f in [lambda:e.env.reset(),lambda:e.step(np.array([0.]*6+[-1])),lambda:e.sim.render(128,128,camera_name='robot0_eye_in_hand')]:
  f();t=time.time()
  for _ in range(50):f()
  print('bench', (time.time()-t)/50)
 e.close()
