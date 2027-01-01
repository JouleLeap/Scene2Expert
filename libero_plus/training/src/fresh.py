"""Freeze a training recipe before building. Run in an empty /work with /opt/source containing only original tasks."""
import os,sys,time,subprocess as sp,concurrent.futures as cf,shutil,json,threading,glob
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
for d in ['logs','data','runs','survey','done','manifests']:P(d).mkdir(exist_ok=True)
def note(*args):print(time.strftime('%Y-%m-%dT%H:%M:%S'),*args,flush=True)
def files(k):
    return sorted(p for p in P('data',k).glob('*.npz') if 'tmp' not in p.name)
def launch(tag,args,expected=None,scale=1.,procs=0,depends=()):
    for dep in depends:dep.result()
    marker=P('done',tag)
    if marker.is_file():return tag
    spec=args.split()
    cmd=[sys.executable,'-Bu']+(['limited.py',str(procs)] if procs else [])+spec
    lg=P('logs',tag+'.log')
    note('start',tag,cmd)
    env=dict(os.environ,LRSCALE=str(scale),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',MUJOCO_GL='egl',PYTHONUNBUFFERED='1')
    if tag=='servo':env['CUDA_VISIBLE_DEVICES']='4'
    with lg.open('ab') as out:
        rc=sp.call(cmd,env=env,stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT)
    if rc:
        note('EXIT',tag,rc)
        raise RuntimeError(tag+': '+lg.read_text(errors='replace')[-800:])
    for k,need in (expected or {}).items():
        fs=files(k)
        if len(fs)!=need:
            note('incomplete',tag,k,len(fs),need)
            raise RuntimeError(f'{tag} made {len(fs)}/{need} in {k}')
        P('manifests',k+'.txt').write_text(''.join(str(p)+'\n' for p in fs))
    marker.write_text(json.dumps(dict(command=cmd,scale=scale,outputs=expected)))
    note('finish',tag)
    return tag
class Lane:
    def __init__(self,njobs):self.pool=cf.ThreadPoolExecutor(njobs);self.jobs=[]
    def do(self,*args,**kw):
        f=self.pool.submit(launch,*args,**kw);self.jobs.append(f);return f
    def join(self):
        for f in self.jobs:f.result()
def init():
    for x in ('checklist','survey','compile','calib'):launch(x,x+'.py')
    shutil.copyfile('deploy/tasks.json','policy/tasks.json')
def main():
    init()
    cpu=Lane(1);vision=Lane(1);other=Lane(1);extra=Lane(1)
    train=Lane(4);aux=Lane(1);ax=Lane(1);slot=Lane(1);shaft=Lane(1);lookup=Lane(1);fuse=Lane(1)
    a1=cpu.do('a1','action_data.py a1 12 12 4000000',{'a1':1440},procs=76)
    a5=cpu.do('a5','recovery.py',{'a5':96},procs=24)
    a7=cpu.do('a7','action_repair.py',{'a7':288},procs=40)
    v1=vision.do('v1','vision_data.py v1 24 2208 1000000',{'v1':960},procs=40)
    v5=vision.do('v5','vision_extra.py v5 10 1200 21000000',{'v5':400},procs=32)
    context=vision.do('context','context_data.py 6 256 33000000',{'context':480},procs=36)
    v9=vision.do('v9','orient_data.py v9 6 2016 75000000 0 1 2 3 4 5 6 7 8 9 11 13 14 15 16 17 18 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39',{'v9':222},procs=32)
    v2=other.do('v2','more.py',{'v2':140,'a2':140},procs=28)
    v4=other.do('v4','action_obstacle.py',{'v4':210,'a4':210},procs=30)
    v6=other.do('v6','action_stream.py a6 3 6 22500000',{'v6':120,'a6':120},procs=32)
    v10=other.do('v10','history10.py',{'v10':128,'a10':128},procs=32)
    v3=extra.do('v3','action_history.py a3 4 8 11000000',{'v3':160,'a3':160},procs=20)
    v8=extra.do('v8','crowded.py',{'v8':144,'a8':144},procs=32)
    link=extra.do('link','linkage.py',{'link':336},procs=32)
    caddy=extra.do('caddy','caddy.py',{'caddy':192},procs=24)
    v12=other.do('v12','action12.py',{'v12':192,'a12':192},procs=32)
    servo=vision.do('servo_data','servo_data.py servo 182000000 5 896 2',{'servo':370},procs=36)
    aux.do('frame','fit_frame.py',depends=[context])
    ax.do('trigger','fit_trigger.py',depends=[context])
    slot.do('az','fit_az.py',depends=[v9])
    slot.do('slot','fit_shelf.py',depends=[caddy])
    aux.do('link_fit','fit_link.py',depends=[link])
    # Train the close-view network separately from the large image caches on devices 0 to 3.
    shaft.do('servo','fit_servo.py',depends=[servo])
    judge_set='a1 a2 a3 a4 a5 a6 a7 a8 a10'+' a12'
    lookup.do('judge','fit_grasp.py judge '+judge_set,depends=[a1,a5,a7,v2,v3,v4,v6,v8,v10]+[v12])
    stages=[('cnn','v1',14,1,[v1]),('cnn2','v1,v2,v3,v4',6,1,[v2,v3,v4]),('cnn3','v1,v2,v3,v4,v5',5,1,[v5]),('cnn4','v1,v2,v3,v4,v5,v6',3,.23,[v6]),('cnn5','v1,v2,v3,v4,v5,v6,v8,v10',2,.088,[v8,v10])]
    prev=[None]*4
    init_from=''
    for name,pool,epochs,rate,needed in stages:
        for k in range(4):
            deps=needed+([prev[k]] if prev[k] else [])
            prev[k]=train.do(f'{name}_fit{k}',f'fit.py {k} {name} {pool} {epochs} {init_from}',scale=rate,depends=deps)
        init_from=name
    fuse.do('fusion','fit_fuse.py cnn5',depends=prev.copy())
    train.do('cnn6_fit1','fit.py 1 cnn6 v1,v2,v3,v4,v5,v6,v8,v10,v12 2 cnn5',scale=.065,depends=[v12,prev[1]])
    for lane in [vision,cpu,other,extra,train,aux,ax,slot,shaft,lookup,fuse]:lane.join()
    out=P('policy')
    paths={'fusion':'cnn5/deploy/fusion','near0':'cnn2/deploy/v0','judge':'judge/deploy/judge','frame':'frame/frame','trigger':'trigger/trigger','yaw':'yaw/yaw','mechanism':'link/mechanism'}
    paths.update({f'v{k}':('cnn6' if k==1 else 'cnn5')+f'/deploy/v{k}' for k in range(4)})
    paths['slot']='slot/slot'
    paths['servo']='servo/e31'
    for k,w in paths.items():shutil.copyfile('runs/'+w+'.pt',out/(k+'.pt'))
    P('lineage.json').write_text(json.dumps(paths,indent=2))
    P('BUILT').write_text(time.strftime('%Y-%m-%dT%H:%M:%S'))
    note('BUILT',len(paths))
if __name__=='__main__':main()
