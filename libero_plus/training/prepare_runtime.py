"""Stage general Python dependencies from a fresh virtual environment. Do not install either task repository there."""
from pathlib import Path
import sys,sysconfig,shutil
if sys.prefix==sys.base_prefix:raise SystemExit('Run this inside the dedicated training virtual environment.')
dst=Path(sys.argv[1]).resolve()
src=Path(sysconfig.get_path('purelib')).resolve()
if src==dst or src in dst.parents:raise SystemExit('Choose a new path outside the virtual environment.')
if (src/'libero').exists():raise SystemExit('LIBERO is loaded through the read-only source mount.')
dst.mkdir(parents=True,exist_ok=False)
for q in ('sim','numeric','images'):(dst/q).mkdir()
# Preserve one resolved package tree. The lab runtime used four read-only trees with this same import order.
shutil.copytree(src,dst/'python',ignore=shutil.ignore_patterns('*.pth','__pycache__','*.pyc','direct_url.json','*.key','.git','*.whl','RECORD'))
