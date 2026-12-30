"""Domain-randomized training patterns (Amendment 2). Patches media_v14/shapes IN MEMORY only; no file there changes.

New families (indices 6, 7, 8 appended to shapes.FAMILIES):
  rf2, rf3, rf4 : K-class piecewise-constant fields from quantile thresholds of a smooth random Fourier field
                  (6 modes, wavelengths 9-30 mm, random orientation and phase). Each class covers >= 8 of the
                  72 probe patches. No radial/concentric construction and no ellipse; the nested and weak
                  generators are never called.
Materials of the new families: per class, E log-uniform in [25, 72] kPa and tau log-uniform in [0.06, 0.29] s,
drawn independently; with probability 0.35 the classes are instead drawn as a low-contrast set
(cumulative factors 1 + U(0.03, 0.30) for E and 1 + U(0.05, 0.35) for tau; base E >= 30, base tau >= 0.07,
 top class capped at 72 kPa / 0.29 s). Classes are permuted.
Seeds follow the shapes.py convention ([seed, 1401|1402|1403, family index]).
"""
import numpy as np
import shapes as S

NEW = ('rf2', 'rf3', 'rf4')
if 'rf2' not in S.FAMILIES:
    S.FAMILIES = tuple(S.FAMILIES) + NEW
    S.CLASSES.update(rf2=2, rf3=3, rf4=4)
    _draw0, _valid0, _material0 = S._draw, S._valid, S._material

    def _draw(rng, family):
        if family not in NEW:
            return _draw0(rng, family)
        k = S.CLASSES[family]
        r = rng.uniform
        lam = r(9., 30., 6); ang = r(0, 2 * np.pi, 6); ph = r(0, 2 * np.pi, 6); amp = rng.normal(size=6)
        kv = (2 * np.pi / lam)[None, :] * np.stack([np.cos(ang), np.sin(ang)])
        smooth = lambda p: (amp * np.cos(p @ kv + ph)).sum(1)
        # thresholds fixed on the probe grid (seed-determined), with random jitter of the class areas
        v = smooth(S._PROBES)
        q = np.sort(np.clip(np.linspace(0, 1, k + 1)[1:-1] + r(-.08, .08, k - 1), .1, .9))
        th = np.quantile(v, q)
        return lambda p: np.searchsorted(th, smooth(p)).astype(int)

    def _valid(y, family):
        if family not in NEW:
            return _valid0(y, family)
        k = S.CLASSES[family]
        return len(np.unique(y)) == k and np.bincount(y, minlength=k).min() >= 8

    def _material(seed, family):
        if family not in NEW:
            return _material0(seed, family)
        k = S.CLASSES[family]
        fi = S.FAMILIES.index(family)
        e = np.random.default_rng([seed, 1402, fi]); t = np.random.default_rng([seed, 1403, fi])
        if e.uniform() < .35:
            fe = np.cumprod(np.r_[1., 1 + e.uniform(.03, .30, k - 1)])
            ft = np.cumprod(np.r_[1., 1 + t.uniform(.05, .35, k - 1)])
            E = e.uniform(30., max(30., 72. / fe[-1])) * fe           # top class stays <= 72 kPa
            tau = t.uniform(.07, max(.07, .29 / ft[-1])) * ft         # top class stays <= 0.29 s
        else:
            E = np.exp(e.uniform(np.log(25.), np.log(72.), k))
            tau = np.exp(t.uniform(np.log(.06), np.log(.29), k))
        return np.stack([e.permutation(E), t.permutation(tau)])

    S._draw, S._valid, S._material = _draw, _valid, _material
    S._field.cache_clear()


def tasks(ids):
    """4 conditions per surface: rf2, rf3, rf4 and one original family (0,1,2,5) in rotation; cells permuted."""
    out = []
    for i in ids:
        cells = np.random.default_rng(907001 + i).permutation(4)
        fams = [6, 7, 8, (0, 1, 2, 5)[i % 4]]
        out += [(i, f, int(l)) for f, l in zip(fams, cells)]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Amendment 4 (round 3, secondary arm S2): nested-like families rfn3, rfn4 (indices 9, 10 appended).
# k concentric classes from thresholds of a circular distance |p - c| perturbed by a random Fourier field
# (5 modes, wavelengths 8-24 mm, max displacement 0.6-2.4 mm). Centre within 3.5 mm of the origin; radii drawn as
# probe-patch quantiles so every class covers >= 6 (rfn4) / 8 (rfn3) patches. No ellipse, no _level,
# no border rule. Materials: the rf-style draw above (wide or low-contrast, permuted).
NEWN = ('rfn3', 'rfn4')
if 'rfn3' not in S.FAMILIES:
    S.FAMILIES = tuple(S.FAMILIES) + NEWN
    S.CLASSES.update(rfn3=3, rfn4=4)
    _draw1, _valid1, _material1 = S._draw, S._valid, S._material

    def _drawn(rng, family):
        if family not in NEWN:
            return _draw1(rng, family)
        k = S.CLASSES[family]
        r = rng.uniform
        c = r(-3.5, 3.5, 2); A = r(.6, 2.4)
        lam = r(8., 24., 5); ang = r(0, 2 * np.pi, 5); ph = r(0, 2 * np.pi, 5); amp = rng.normal(size=5)
        amp = amp / np.abs(amp).sum()
        kv = (2 * np.pi / lam)[None, :] * np.stack([np.cos(ang), np.sin(ang)])
        dist = lambda p: np.hypot(*(p - c).T) + A * (amp * np.cos(p @ kv + ph)).sum(1)
        v = dist(S._PROBES)
        q = np.sort(np.clip(np.linspace(0, .85, k + 1)[1:-1] + r(-.07, .07, k - 1), .1, .85))
        th = np.quantile(v, q)
        return lambda p: np.searchsorted(th, dist(p)).astype(int)

    def _validn(y, family):
        if family not in NEWN:
            return _valid1(y, family)
        k = S.CLASSES[family]
        return len(np.unique(y)) == k and np.bincount(y, minlength=k).min() >= (8 if k == 3 else 6)

    def _materialn(seed, family):
        if family not in NEWN:
            return _material1(seed, family)
        k = S.CLASSES[family]                            # same draw as rf2-rf4 (copied, so rf2-rf4 are untouched)
        fi = S.FAMILIES.index(family)
        e = np.random.default_rng([seed, 1402, fi]); t = np.random.default_rng([seed, 1403, fi])
        if e.uniform() < .35:
            fe = np.cumprod(np.r_[1., 1 + e.uniform(.03, .30, k - 1)])
            ft = np.cumprod(np.r_[1., 1 + t.uniform(.05, .35, k - 1)])
            E = e.uniform(30., max(30., 72. / fe[-1])) * fe
            tau = t.uniform(.07, max(.07, .29 / ft[-1])) * ft
        else:
            E = np.exp(e.uniform(np.log(25.), np.log(72.), k))
            tau = np.exp(t.uniform(np.log(.06), np.log(.29), k))
        return np.stack([e.permutation(E), t.permutation(tau)])

    S._draw, S._valid, S._material = _drawn, _validn, _materialn
    S._field.cache_clear()


def tasks_r3(ids):
    """Amendment 4 S2: rfn3, rfn4, one of rf2/rf3/rf4 and one original seen family (0,1,2,5) per surface."""
    out = []
    for i in ids:
        cells = np.random.default_rng(907301 + i).permutation(4)
        fams = [9, 10, (6, 7, 8)[i % 3], (0, 1, 2, 5)[(i // 3) % 4]]
        out += [(i, f, int(l)) for f, l in zip(fams, cells)]
    return out
