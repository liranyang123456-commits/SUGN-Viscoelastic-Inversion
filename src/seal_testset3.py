"""Amendment 4: SHA-256 of every T3 (23000-23039) cache file, written once to eval3/TESTSET_r3.sha256 (never overwritten)."""
import hashlib, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
c = HERE / 'work' / 'cache'
out = HERE / 'eval3' / 'TESTSET_r3.sha256'
assert not out.exists(), 'already sealed'
files = sorted(p for d in ('obs', 'geom', 'reference') for p in (c / d).glob('023*.npz'))
n = {d: sum(p.parent.name == d for p in files) for d in ('obs', 'geom', 'reference')}
assert n == {'obs': 960, 'geom': 160, 'reference': 960}, n
out.parent.mkdir(exist_ok=True)
out.write_bytes(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()} *{p.parent.name}/{p.name}\n' for p in files).encode())
print('sealed', n)
