"""Validate the public evaluation archive with the Python standard library."""
from pathlib import Path
from collections import defaultdict, Counter
from math import dist
import csv, hashlib, json

base = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run this script with assertions enabled.")


def rows(name):
    with (base / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


for entry in (base / 'SHA256SUMS').read_text().splitlines():
    digest, path = entry.split('  ', 1)
    assert hashlib.sha256((base / path).read_bytes()).hexdigest() == digest, path
assert len(rows('index.csv')) == 43
for r in rows('index.csv'):
    assert len(rows(r['file'])) == int(r['rows'])
groups = defaultdict(dict)
cases = set()
for r in rows('cases.csv'):
    task, split, model = r['task'], r['split'], r['model']
    case, hit = int(r['case_id']), int(r['first_hit_step'])
    g = groups[task, split, model]
    assert 0 <= hit <= (30 if task == 'Push-T' else 50)
    assert int(r['success']) == int(hit > 0) and case not in g
    g[case] = hit
    cases.add((task, split, case))
assert len(cases) == 700 and sum(map(len, groups.values())) == 5150
assert len(groups) == len(rows('results.csv')) == 58
observed = set()
for r in rows('results.csv'):
    key = task, split, model = r['task'], r['split'], r['model']
    assert key not in observed
    observed.add(key)
    g = groups[key]
    n = int(r['n'])
    assert sorted(g) == list(range(1, n + 1))
    wins = sum(v > 0 for v in g.values())
    assert wins == int(r['successes'])
    table = 'tables/1a.csv' if split == 'Original' else 'tables/1b.csv'
    paper = next(x for x in rows(table) if x['Model'] == model)
    assert 100 * wins / n == float(r['success_pct']) == float(paper[task])
assert set(groups) == observed
for r in rows('tables/1b.csv'):
    if r['Mean'] != '—':
        assert float(r['Mean']) == sum(float(r[t]) for t in ('Push-T','Two-Room','Reacher','Cube')) / 4
paths = defaultdict(list)
for r in rows('cube/positions.csv'):
    key = int(r['case_id']), r['model']
    points = paths[key]
    assert int(r['step']) == len(points)
    xyz, goal = [[float(r[prefix + c]) for c in 'xyz'] for prefix in ('block_', 'target_')]
    assert abs(dist(xyz, goal) - float(r['distance_m'])) < 1e-7
    points.append((xyz, goal, float(r['distance_m'])))
assert len(paths) == 300
ids = json.loads((base / 'cube/ids.json').read_text())
for (i, model), points in paths.items():
    assert len(points) == 51 and points[0][2] > 0.04
    first = next((j for j, v in enumerate(points) if v[2] <= 0.04), 0)
    assert first == groups['Cube', 'Generalization', model][i]
    if i not in ids:
        continue
    directory = base / 'cube' / str(i)
    obj = json.loads((directory / 'trace.json').read_text())
    k = {'SM E1':'e1', 'SM E2':'e2', 'LeWM':'lewm'}[model]
    data = obj[k]
    assert data['first'] == first and len(data['actions']) == len(data['states']) == 50
    assert len(data['distances']) == 51 and all(len(a) == 5 for a in data['actions'])
    for j, (xyz, goal, error) in enumerate(points):
        state = data['states'][j-1] if j else obj['initial']
        assert len(state) == 41 and dist(state[14:17], xyz) < 1e-7
        assert goal == obj['goal'] and abs(error - data['distances'][j]) < 1e-7
        assert (directory / (f'{k}_{j}.png' if j else 'start.png')).is_file()
    assert (directory / 'goal.png').is_file()
assert len(list((base / 'cube').rglob('*.png'))) == 760
a, b = [groups['Cube', 'Generalization', m] for m in ('SM E1','LeWM')]
assert Counter((bool(a[i]), bool(b[i])) for i in a) == {(1,1):39,(1,0):43,(0,1):2,(0,0):16}
loss = rows("loss_cases.csv")
assert len(loss) == len({(r["variant"], r["epoch"], r["split"], r["case_id"]) for r in loss}) == 1800
for r in loss:
    t = int(r["first_hit_step"])
    assert t in range(51) and (t > 0) == bool(int(r["success"]))
for name in ("L1", "L2"):
    for row in rows("tables/" + name + ".csv"):
        key = row.get("ID") or {"Full objective":"A0", "LeWM":"LeWM", "Prediction only":"C5"}[row["Model"]]
        epoch = row.get("Epoch", "1").replace("Official","0")
        for col, split, end in [("Original","Original",50), ("New R1","Generalization",25), ("New final","Generalization",50)]:
            steps = [int(x["first_hit_step"]) for x in loss if (x["variant"],x["epoch"],x["split"]) == (key,epoch,split)]
            assert len(steps) == 100 and row[col] == str(sum(0 < t <= end for t in steps)) + "%"
print("Verified 1,800 Two-Room loss records.")
print('Verified 43 table files, 700 tasks, 5,150 outcomes, 300 Cube trajectories and 760 images.')
