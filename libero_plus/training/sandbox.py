"""Offline environment for rebuilding the controller from original LIBERO assets on a Linux host."""
import argparse,json,sys,shutil,subprocess as sp,os
from pathlib import Path as P
def build_args(source,runtime,w,config):
    argv=['taskset','-c','0-255','bwrap','--new-session','--die-with-parent','--unshare-all','--clearenv','--cap-drop','ALL']
    def ro(a,b=None):
        argv.extend(['--ro-bind',str(a),str(b or a)])
    for q in ['/usr/bin','/usr/lib','/usr/lib64','/usr/share','/etc/ld.so.cache','/etc/fonts','/sys']:
        if P(q).exists():ro(q)
    argv+=['--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--tmpfs','/dev/shm','--dir','/tmp/empty','--dir','/tmp/home']
    ro('/proc/driver/nvidia')
    for n in ('nvidiactl','nvidia-uvm','nvidia-uvm-tools',*['nvidia'+str(j) for j in range(8)]):
        if P('/dev/'+n).exists():argv+=['--dev-bind','/dev/'+n,'/dev/'+n]
    ro(source,'/opt/source')
    for n in ('python','sim','numeric','images'):ro(runtime/n,'/opt/'+n)
    ro(config,'/opt/config')
    ro(config.parent/'bin','/opt/bin')
    argv+=['--bind',str(w),'/work','--chdir','/work']
    env=dict(HOME='/tmp/home',PATH='/opt/bin:/usr/bin:/bin',LC_ALL='C.UTF-8',LIBERO_CONFIG_PATH='/opt/config',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
             PYNPUT_BACKEND='dummy',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',NUMBA_CACHE_DIR='/tmp/numba',MPLCONFIGDIR='/tmp/mpl',
             MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',PYTHONPATH='/opt/source:/opt/sim:/opt/numeric:/opt/images:/opt/python',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',MUJOCO_EGL_DEVICE_ID='0',PYTHONHASHSEED='0')
    for k,v in env.items():argv+=['--setenv',k,v]
    return argv
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=P)
    p.add_argument('--runtime',required=True,type=P)
    p.add_argument('--workspace',required=True,type=P)
    p.add_argument('--cpus',default='0-255')
    p.add_argument('--empty',action='store_true',help='Open a shell with an empty /work instead of running the training recipe.')
    p.add_argument('--resume',action='store_true',help='Continue a build in the same isolated work directory.')
    a=p.parse_args()
    work=a.workspace.resolve();source=a.source.resolve();runtime=a.runtime.resolve()
    if not (source/'libero/libero/bddl_files').is_dir() or len(list((source/'libero/libero/bddl_files').glob('*/*.bddl')))!=40:p.error('Use the output of prepare_source.py.')
    if not all((runtime/n).is_dir() for n in ['python','sim','numeric','images']):p.error('Run prepare_runtime.py on a clean training installation.')
    if a.resume:
        if not (work/'fresh.py').exists() or a.empty:p.error('Resume requires a training workspace.')
    elif a.empty:work.mkdir(parents=True,exist_ok=False)
    else:shutil.copytree(P(__file__).resolve().parent/'src',work,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    host=work.parent/(work.name+'-mounts');cfg=host/'config';cfg.mkdir(parents=True,exist_ok=True)
    link=host/'bin/python';link.parent.mkdir(exist_ok=True)
    if not link.is_symlink():link.symlink_to('/usr/bin/python3')
    path='/opt/source/libero/libero'
    (cfg/'config.yaml').write_text(json.dumps(dict(benchmark_root=path,bddl_files=path+'/bddl_files',assets=path+'/assets',init_states='/tmp/empty',datasets='/tmp/empty')))
    args=build_args(source,runtime,work,cfg)
    args[2]=a.cpus
    if a.empty:args+=['/bin/bash','--noprofile','--norc']
    else:args+=['/usr/bin/python3','-Bu','fresh.py']
    sys.exit(sp.call(args,env={'PATH':'/usr/bin:/bin'}))
if __name__=='__main__':main()
