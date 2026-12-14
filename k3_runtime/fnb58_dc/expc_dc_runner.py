"""K3-side runner for synchronized FNB58 DC + Exp. C joint-window capture."""
from pathlib import Path as P
import os, time, subprocess as sp, sys, hashlib, fcntl, socket, json

assert socket.gethostname() == 'k3'
lock = open('/tmp/k3-fnb58-session.lock', 'a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def guard():
    if sp.run(['fuser', '/dev/tcm'], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=3).returncode != 1:
        raise RuntimeError('TCM busy')
    temps = [int(f.read_text()) for f in P('/sys/class/thermal').glob('thermal_zone*/temp')]
    assert temps and max(temps) < 85000, temps
    return max(temps)

def mark(tag):
    print(tag, time.monotonic_ns(), flush=True)

def rest(sec=5):
    mark('begin_idle')
    time.sleep(sec)
    mark('end_idle')

run_id = sys.argv[1]
mode = sys.argv[2]  # 'smoke' or 'full'
work = P('/tmp/k3_validation_20261215')
bin_path = work / 'k3_expc_dc'
assert bin_path.exists(), f'missing {bin_path}'
out_dir = work / run_id
out_dir.mkdir(parents=True, exist_ok=True)
print('run', out_dir, sys.version.split()[0], 'thermal', guard(), flush=True)

# 5 arms: (tag, policy_id)
arms = [
    ('phy_only', 0),
    ('dynamic', 3),
    ('deliv_ttl', 4),
    ('full_tcm', 6),
    ('full_dram', 7),
]

if mode == 'smoke':
    # 2 arms x 8000 slots (4.0s each -> 2.0s trimmed window)
    n_slots = 8000
    rounds = [[('phy_only', 0), ('deliv_ttl', 4), ('full_tcm', 6)]]
    rest(4)
else:
    # 3 rotated rounds x 5 arms x 16,000 slots (8.0s each -> 6.0s trimmed window = 48,000 slots/arm!)
    n_slots = 16000
    rounds = [
        [arms[0], arms[1], arms[2], arms[3], arms[4]],
        [arms[2], arms[3], arms[4], arms[0], arms[1]],
        [arms[4], arms[0], arms[1], arms[2], arms[3]],
    ]
    rest(5)

idx = 0
for r, seq in enumerate(rounds):
    for tag, pid in seq:
        print('thermal', guard(), flush=True)
        jout = str(out_dir / f'{r}_{tag}.json')
        cmd = [str(bin_path), str(pid), '2', str(n_slots), '550', '180', str(r), jout, tag]
        sp.run(cmd, check=True, timeout=30)
        d = json.loads(P(jout).read_text())
        assert d['decode_fail'] == 0, d
        idx += 1
    rest(4 if mode == 'smoke' else 5)

print('complete', guard(), flush=True)
