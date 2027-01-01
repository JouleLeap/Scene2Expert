"""Bound host concurrency. The shard identifiers and all generation inputs are unchanged."""
import sys,runpy,multiprocessing as mp
limit=int(sys.argv[1])
pool=mp.Pool
def bounded(processes=None,*a,**kw):
    return pool(min(limit,processes or limit),*a,**kw)
mp.Pool=bounded
sys.argv=sys.argv[2:]
runpy.run_path(sys.argv[0],run_name='__main__')
