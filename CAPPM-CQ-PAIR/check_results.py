"""Print the four-arm comparison from aggregate validation results, with no model or data files."""
import csv
from pathlib import Path

TASKS = ('ANM', 'ANM_early', 'ANM_MMSE', 'ADNI', 'ADNI_early', 'ADNI_MMSE')
ARMS = ('CAPPM', 'CQ_PAIR', 'CAPPM+V2', 'CQ_PAIR+V2')

def main():
    scores = {}
    with (Path(__file__).parent / 'results' / 'validation.csv').open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            key = row['task'], row['method']
            if key in scores or int(row['n_seeds']) != 5:
                raise ValueError(f'Duplicate key or wrong number of seeds for {key}')
            vals = [float(row[c]) for c in ('macro_f1', 'accuracy')]
            if not all(0 <= v <= 1 for v in vals):
                raise ValueError(f'Invalid rates for {key}')
            scores[key] = vals
    if set(scores) != {(t, a) for t in TASKS for a in ARMS}:
        raise ValueError('Expected six tasks and four methods per task')
    for k, name in enumerate(('Macro-F1','Accuracy')):
        print(name, '(%, deltas in percentage points)')
        print(f'{"Task":14}', *(f'{a:>11}' for a in ARMS), '  vs CAPPM    vs CQ')
        for task in TASKS:
            x = [100*scores[task, a][k] for a in ARMS]
            print(f'{task:14}', *(f'{v:11.2f}' for v in x), f'{x[3]-x[0]:+10.2f} {x[3]-x[1]:+8.2f}')

if __name__ == '__main__':
    main()
