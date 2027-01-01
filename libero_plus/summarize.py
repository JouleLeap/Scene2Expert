"""Compute pooled and stratified rates from native rollouts or the released episode CSV."""
from pathlib import Path
from collections import Counter
import argparse,json,csv
def emit(path,records):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def split(data,keys):
    groups={}
    for d in data:groups.setdefault(tuple(d[k] for k in keys),[]).append(d['success'])
    return [dict(**dict(zip(keys,g)),n=len(v),successes=sum(v),failures=len(v)-sum(v),percent=round(100*sum(v)/len(v),4)) for g,v in sorted(groups.items())]
def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('results',type=Path);q.add_argument('--out',required=True,type=Path)
    args=q.parse_args();out=args.out
    if args.results.is_file():
        with args.results.open(encoding='utf-8-sig',newline='') as f:records=list(csv.DictReader(f))
    else:records=[json.loads(p.read_text()) for p in sorted((args.results/'episodes'/'policy').glob('*/*.json'))]
    if not records:q.error('No episode records.')
    data=[];seen=set()
    for d in records:
        key=(d['suite'],int(d['id']))
        if key in seen:q.error(f'Duplicate variant {key}')
        seen.add(key)
        if d['stop']=='exception':q.error(f'Unresolved runtime error {key}')
        data.append(dict(suite=key[0],id=key[1],category=d['category'],success=int(d['success']),steps=int(d['steps']),language=d['language'],stop=d['stop']))
    out.mkdir(parents=True,exist_ok=True)
    suites=split(data,['suite']);cats=split(data,['category']);joint=split(data,['suite','category'])
    emit(out/'episodes.csv',data);emit(out/'suites.csv',suites);emit(out/'categories.csv',cats);emit(out/'suite_category.csv',joint)
    n=len(data);k=sum(d['success'] for d in data);macro=sum(x['successes']/x['n'] for x in cats)*100/len(cats)
    summary=dict(successes=k,episodes=n,percent=100*k/n,category_macro_percent=macro,full=n==10030)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'{k:,}/{n:,} ({100*k/n:.2f}%). Equal weight per category: {macro:.2f}%.')
if __name__=='__main__':main()
