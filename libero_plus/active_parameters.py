"""Count distinct learned parameters used per episode, including predictions rejected by gates."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

NETS = {'trigger': 'trigger', 'station': 'frame', 'fusion': 'fusion', 'yaw': 'yaw',
        'servo': 'servo', 'extension': 'mechanism', 'compartment': 'slot', 'lift': 'judge'}
LOCATOR = {'Long': 'v0', 'Goal': 'v1', 'Object': 'v2', 'Spatial': 'v3'}

def count(episodes, controller):
    import sys
    sys.path.insert(0, str(controller))
    from camera import kinds
    from predict import model
    sizes = {p.stem: sum(a.numel() for a in model(str(controller), p.stem).parameters())
             for p in sorted(controller.glob('*.pt'))}
    for path in sorted(episodes.glob('*/*.json')):
        d = json.loads(path.read_text(encoding='utf-8'))
        if d['stop'] == 'exception':
            raise ValueError(f'Incomplete episode {path}')
        tags = {event[0] for event in d['pred']}
        used = {NETS[tag] for tag in tags if tag in NETS}
        # localize always runs the suite locator. Long also runs near0, even on early return.
        if tags.intersection(kinds):
            used.add(LOCATOR[d['suite']])
            if d['suite'] == 'Long':
                used.add('near0')
        yield dict(suite=d['suite'], id=d['id'], active_parameters=sum(sizes[k] for k in used),
                   networks=' '.join(sorted(used)))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='run.py output directory or active_parameters.csv')
    p.add_argument('--controller', type=Path, default=Path(__file__).resolve().parent/'controller')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.source.is_file():
        with args.source.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
    else:
        rows = list(count(args.source/'episodes'/'policy', args.controller.resolve()))
    if not rows:
        p.error('No episode records found.')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out/'active_parameters.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print('suite episodes mean median p95 maximum')
    for group in ['All', 'Spatial', 'Object', 'Goal', 'Long']:
        v = sorted(int(d['active_parameters']) for d in rows if group == 'All' or d['suite'] == group)
        if v:
            print(group, len(v), round(statistics.mean(v), 2), statistics.median(v),
                  v[math.ceil(.95*len(v))-1], v[-1])
if __name__ == '__main__':
    main()
