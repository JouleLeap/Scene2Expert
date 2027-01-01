"""Count online decisions from saved native episodes. No simulator is needed."""
from pathlib import Path
import argparse,csv,json
from collections import Counter
import numpy as np

DESCRIPTIONS = {
    'trigger': 'Check workcell alignment',
    'station': 'Estimate a new working frame',
    'fusion': 'Fuse wrist observations',
    'yaw': 'Estimate object orientation',
    'servo': 'Estimate a close-range grasp correction',
    'extension': 'Estimate mechanism state',
    'compartment': 'Locate the compartment',
    'lift': 'Test a grasp',
    'recover': 'Begin grasp recovery',
    'retry': 'Close the fingers again after recovery',
    'withdraw': 'Withdraw after an unsuccessful grasp',
}

def events(record):
    d=json.loads(record.read_text(encoding='utf-8'))
    preds=d.get('pred')
    c=Counter(item[0] for item in preds) if isinstance(preds,list) else Counter()
    with np.load(record.with_suffix('.npz'),allow_pickle=False) as a:
        phases=a['stage'].tolist()
    pending=False
    prev=None
    for stage in phases:
        if stage==prev:
            continue
        prev=stage
        if stage in ('recover','withdraw'):
            c[stage]+=1
            pending=stage=='recover'
        if stage=='close' and pending:
            c['retry']+=1
            pending=False
    return dict(suite=d['suite'],id=d['id'],success=int(d['success']),
                **{k:c[k] for k in DESCRIPTIONS})

def save(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path,help='Evaluation output directory or an existing event_counts.csv')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.directory.is_file():
        with args.directory.open(encoding='utf-8-sig',newline='') as f:
            data=[{k:v if k=='suite' else int(v) for k,v in d.items()} for d in csv.DictReader(f)]
    else:
        data=[events(r) for r in sorted((args.directory/'episodes'/'policy').glob('*/*.json'))]
    if not data:p.error('No episodes found.')
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    save(out/'event_counts.csv',data)
    stats=[]
    for k,description in DESCRIPTIONS.items():
        x=[d for d in data if d[k]>0]
        stats.append(dict(event=k,description=description,occurrences=sum(d[k] for d in x),
                          episodes=len(x),successful_episodes=sum(d['success'] for d in x)))
    save(out/'activity.csv',stats)
    print(len(data),'episodes')
if __name__=='__main__':main()
