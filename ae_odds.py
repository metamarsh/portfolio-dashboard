r"""
ae_odds.py

One shared statistics module for "plain odds" and "adjusted odds" in paired backtest tests of the Asymmetric Edge
strategy. Written Friday, November 27, 2026 (afternoon, Mountain) after the Long History Research run found that the
adjusted-odds formula in use since November 12, 2026 does not give back the plain odds for a family of one.

Folder:
C:\Users\tyler\OneDrive\PROJECTS\Strategy Backtesting System\Basket Research\Odds Method Calibration 2026-11-27\

What is here
  1. Resampling helpers (paired circular block bootstrap of months, the same scheme as
     C:\Users\tyler\OneDrive\PROJECTS\Strategy Backtesting System\Basket Research\Long History Research 2026-11-27\00 Engine Freeze and Grid\Protocol Stats\protocol_stats.py).
  2. SortinoFamily: the grid-mean Sortino gain of every setting of a family against one baseline, on any set of
     resamples, from month counts (one matrix product). It also returns the gain with the no-effect condition imposed
     (a constant monthly drag that makes the gain exactly zero) and a per-resample standard error.
  3. The candidate family adjustments, all as functions of a matrix of resampled gains. Every one returns
     p-values; odds = 1 - p.

Every strategy number these functions are applied to is a backtest.

Revised the same afternoon after the two outside reads (GPT-6.2 Sol and Gemini 4 Neon): tied resamples now take the
cautious rank, the within-sample drag solve is capped and checked, inputs are checked for missing values, a family
may give each setting its own baseline rows (SortinoFamily.from_pairs), and the scaled-rank candidates were added.
The first version is kept beside this file as ae_odds.py.bak_20261127_before-outside-reads; the calibration runs
made with it give the same p-values under this one (checked on real families before the swap).

Nothing in this module reads or writes a file. NumPy only.
"""
import math

import numpy as np

BAR = 0.90
SQRT12 = math.sqrt(12.0)


# =====================================================================================================================
# 1. Resampling
# =====================================================================================================================
def block_starts(rng, n, nboot, block=12):
    """Random circular block starts: int64 [nboot, ceil(n / block)], each in 0 .. n-1."""
    return rng.integers(0, n, size=(nboot, math.ceil(n / block)))


def expand_blocks(starts, n, block=12):
    """Positions of each resample: the concatenation of (start + 0..block-1) % n over its starts, cut to n months.
    Identical to protocol_stats.make_indices for the same starts."""
    starts = np.asarray(starts, dtype=np.int64)
    return ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(starts.shape[0], -1)[:, :n]


def make_indices(seed, n, nboot, block=12):
    rng = np.random.default_rng(seed)
    return expand_blocks(block_starts(rng, n, nboot, block), n, block)


def counts_from_indices(idx, n_pop=None):
    """How many times each of the n_pop source months appears in each resample: float64 [nboot, n_pop]."""
    idx = np.asarray(idx, dtype=np.int64)
    B = idx.shape[0]
    n_pop = int(idx.max()) + 1 if n_pop is None else int(n_pop)
    flat = (idx + (np.arange(B, dtype=np.int64) * n_pop)[:, None]).ravel()
    return np.bincount(flat, minlength=B * n_pop).reshape(B, n_pop).astype(np.float64)


# =====================================================================================================================
# 2. The Sortino family engine
# =====================================================================================================================
def sortino_direct(R, bil):
    """The engine's Sortino on month-end returns (the formula protocol_stats.sortino documents):
    (CAGR - BIL's annualized return) / (sqrt(mean over all months of min(r - bil, 0)^2) * sqrt(12)); 0 when the
    downside deviation is 0. R: [..., n]; bil: [n]."""
    R = np.asarray(R, dtype=np.float64)
    f = np.asarray(bil, dtype=np.float64)
    n = R.shape[-1]
    cg = np.expm1(np.log1p(R).sum(axis=-1) * (12.0 / n))
    rfa = np.expm1(np.log1p(f).sum(axis=-1) * (12.0 / n))
    dd = np.sqrt(np.mean(np.minimum(R - f, 0.0) ** 2, axis=-1)) * SQRT12
    return np.where(dd > 0, (cg - rfa) / np.where(dd > 0, dd, 1.0), 0.0)


def grid_gain_direct(variant, base, bil):
    """Mean over cells of Sortino(variant) - Sortino(base). variant, base: [cells, n]."""
    return float(np.mean(sortino_direct(variant, bil) - sortino_direct(base, bil)))


class SortinoFamily:
    """A family of k settings, each scored against a baseline on the same n months.

    The usual case: every setting is scored on the same cells against one baseline.
        base:     [cells, n] monthly returns of the baseline (the standing configuration)
        variants: [k, cells, n] monthly returns of each setting, same cells in the same order
        bil:      [n] BIL's monthly return (the Sortino's target return)
    The general case (SortinoFamily.from_pairs): each setting brings its own rows and its own baseline rows, and
    its gain is the mean Sortino of its rows minus the mean Sortino of its baseline's rows (with equal row counts
    paired in order, that is the mean of the paired differences).

    Sortino does not depend on the order of months, so on a resample that draws month t c_t times every sum the
    formula needs is a count-weighted sum, and all resamples are one matrix product: counts [B, n] @ features.
    """

    def __init__(self, base, variants, bil, names=None, extras=True):
        variants = np.asarray(variants, dtype=np.float64)
        if variants.ndim == 2:
            variants = variants[None]
        base = np.asarray(base, dtype=np.float64)
        self._build([(variants[s], base) for s in range(variants.shape[0])], bil, names, extras)

    @classmethod
    def from_pairs(cls, pairs, bil, names=None, extras=True):
        """pairs: a list of (setting rows [r_s, n], baseline rows [q_s, n]), one per setting."""
        self = cls.__new__(cls)
        self._build([(np.asarray(v, dtype=np.float64), np.asarray(b, dtype=np.float64)) for v, b in pairs], bil,
                    names, extras)
        return self

    def _build(self, pairs, bil, names, extras):
        bil = np.asarray(bil, dtype=np.float64)
        if bil.ndim != 1 or not np.isfinite(bil).all() or (bil <= -1).any():
            raise ValueError("bil must be one finite series above -100%")
        n = bil.shape[0]
        k = len(pairs)
        ubase, base_of = [], []
        for v, b in pairs:
            if v.ndim != 2 or b.ndim != 2 or v.shape[1] != n or b.shape[1] != n:
                raise ValueError(f"shapes: setting {v.shape}, baseline {b.shape}, months {n}")
            if not (np.isfinite(v).all() and np.isfinite(b).all()):
                raise ValueError("missing or non-finite values in the returns")
            if (v <= -1).any() or (b <= -1).any():
                raise ValueError("a monthly return of -100% or worse")
            for i, u in enumerate(ubase):
                if u is b or (u.shape == b.shape and np.array_equal(u, b)):
                    base_of.append(i)
                    break
            else:
                ubase.append(b)
                base_of.append(len(ubase) - 1)
        self.k, self.n = k, n
        self.pairs, self.bil, self.extras = pairs, bil, bool(extras)
        self.names = [str(x) for x in (names if names is not None else range(k))]
        self.rows = [p[0].shape[0] for p in pairs]
        self.cells = self.rows[0]
        self.base_of = base_of
        self.base = pairs[0][1]
        self.variants = np.stack([p[0] for p in pairs]) if len(set(self.rows)) == 1 else None
        V = np.concatenate([p[0] for p in pairs], axis=0).T            # [n, all setting rows]
        Bm = np.concatenate(ubase, axis=0).T                           # [n, all distinct baseline rows]
        E = V - bil[:, None]
        Eb = Bm - bil[:, None]
        blocks = [np.log1p(Bm), np.minimum(Eb, 0.0) ** 2, np.log1p(V), np.minimum(E, 0.0) ** 2]
        if extras:
            R1 = 1.0 / (1.0 + V)
            blocks += [R1, R1 * R1, np.minimum(E, 0.0), (E < 0).astype(np.float64)]
        blocks.append(np.log1p(bil)[:, None])
        self.F = np.ascontiguousarray(np.concatenate(blocks, axis=1))
        nv, nb = V.shape[1], Bm.shape[1]
        o = 0
        self._s = {}
        for key, w in (("Lb", nb), ("Db", nb), ("Lv", nv), ("Dv", nv)) + \
                ((("R1", nv), ("R2", nv), ("D1", nv), ("I", nv)) if extras else ()) + (("lf", 1),):
            self._s[key] = slice(o, o + w)
            o += w
        # which setting each setting-row column belongs to, and the averaging weights
        self.vcols, self.bcols = [], []
        self.col_setting = np.empty(nv, dtype=np.intp)
        self.Wv = np.zeros((nv, k))
        self.Wb = np.zeros((nb, k))
        bstart = np.concatenate([[0], np.cumsum([u.shape[0] for u in ubase])]).astype(int)
        o = 0
        for s_, (v, b) in enumerate(pairs):
            r = v.shape[0]
            self.vcols.append(slice(o, o + r))
            self.col_setting[o:o + r] = s_
            self.Wv[o:o + r, s_] = 1.0 / r
            o += r
            i = base_of[s_]
            self.bcols.append(slice(int(bstart[i]), int(bstart[i + 1])))
            self.Wb[self.bcols[-1], s_] = 1.0 / (bstart[i + 1] - bstart[i])

    # ----------------------------------------------------------------------------------------------------------------
    def subset(self, which):
        which = list(which)
        return SortinoFamily.from_pairs([self.pairs[i] for i in which], self.bil, [self.names[i] for i in which],
                                        self.extras)

    def shifted(self, delta):
        """The same family with a constant monthly drag delta[s] taken off every return of setting s (exact)."""
        d = np.asarray(delta, dtype=np.float64).reshape(self.k)
        return SortinoFamily.from_pairs([(v - d[s], b) for s, (v, b) in enumerate(self.pairs)], self.bil, self.names,
                                        self.extras)

    def _direct(self, d=None):
        out = np.empty(self.k)
        for s, (v, b) in enumerate(self.pairs):
            vv = v if d is None else v - d[s]
            out[s] = sortino_direct(vv, self.bil).mean() - sortino_direct(b, self.bil).mean()
        return out

    def observed(self):
        """The observed gains [k], computed directly."""
        return self._direct()

    def null_shift_exact(self, target=0.0, lo=-0.02, hi=0.02, iters=60):
        """delta[s] such that the directly computed gain of setting s, with delta[s] taken off every monthly return,
        equals target[s]. Bisection, which assumes the gain falls as the drag rises (true while the Sortino levels
        are positive; the end points and the gain left at the end are checked)."""
        tgt = np.broadcast_to(np.asarray(target, dtype=np.float64), (self.k,)).copy()
        a = np.full(self.k, lo)
        b = np.full(self.k, hi)
        fa, fb = self._direct(a) - tgt, self._direct(b) - tgt
        if not (np.all(fa > 0) and np.all(fb < 0)):
            raise RuntimeError("the null shift is outside the search range")
        for _ in range(iters):
            m = 0.5 * (a + b)
            up = (self._direct(m) - tgt) > 0
            a = np.where(up, m, a)
            b = np.where(up, b, m)
        d = 0.5 * (a + b)
        left = np.abs(self._direct(d) - tgt).max()
        if left > 1e-9:
            raise RuntimeError(f"the null shift did not converge (gain left {left:.2e})")
        return d

    # ----------------------------------------------------------------------------------------------------------------
    def products(self, C):
        """counts [B, n] @ features. Returns (P [B, columns], ns [B, 1] = months in each resample)."""
        C = np.ascontiguousarray(C, dtype=np.float64)
        if C.ndim != 2 or C.shape[1] != self.n:
            raise ValueError("counts must be a [resamples, months] array")
        return C @ self.F, C.sum(axis=1, keepdims=True)

    @staticmethod
    def _sortino_from_sums(sumL, sumD, sumF, ns):
        cg = np.expm1(sumL * (12.0 / ns))
        rfa = np.expm1(sumF * (12.0 / ns))
        dd = np.sqrt(np.maximum(sumD, 0.0) / ns) * SQRT12
        ok = dd > 0
        return np.where(ok, (cg - rfa) / np.where(ok, dd, 1.0), 0.0), cg, rfa, dd

    def base_levels_from_products(self, P, ns):
        """Each setting's baseline level on each resample: mean Sortino over its baseline rows, [B, k]."""
        s = self._s
        return self._sortino_from_sums(P[:, s["Lb"]], P[:, s["Db"]], P[:, s["lf"]], ns)[0] @ self.Wb

    def base_downside_from_products(self, P, ns):
        """Each setting's baseline downside deviation on each resample (mean over its baseline rows), [B, k]. A
        resample that leaves out bad months has a small one, and that is what stretches every gain."""
        s = self._s
        return self._sortino_from_sums(P[:, s["Lb"]], P[:, s["Db"]], P[:, s["lf"]], ns)[3] @ self.Wb

    def gains_from_products(self, P, ns, delta=None):
        """Gains [B, k] from products. delta ([k] or [B, k]): a constant monthly drag taken off each setting's
        returns, applied through a second-order expansion in delta that keeps each month on the side of the target
        it started on (measured against the exact drag in "Gate Checks.py" and "Drag Expansion Check.py"; use
        shifted() where exactness matters). Needs extras=True."""
        s = self._s
        B = P.shape[0]
        Sb = self.base_levels_from_products(P, ns)
        sumL, sumD = P[:, s["Lv"]], P[:, s["Dv"]]
        if delta is not None:
            if not self.extras:
                raise ValueError("delta needs extras=True")
            d = np.asarray(delta, dtype=np.float64)
            d = np.broadcast_to(d if d.ndim == 2 else d[None, :], (B, self.k))
            dd_ = d[:, self.col_setting]
            sumL = sumL - dd_ * P[:, s["R1"]] - 0.5 * dd_ * dd_ * P[:, s["R2"]]
            sumD = sumD - 2.0 * dd_ * P[:, s["D1"]] + dd_ * dd_ * P[:, s["I"]]
        Sv = self._sortino_from_sums(sumL, sumD, P[:, s["lf"]], ns)[0]
        return Sv @ self.Wv - Sb

    def gains(self, C, delta=None):
        P, ns = self.products(C)
        return self.gains_from_products(P, ns, delta)

    def null_shift_from_products(self, P, ns, target=0.0, iters=8, h=1e-6, max_step=0.005, tol=1e-9):
        """delta [B, k] that sets each row's gain to target, by Newton steps on the expansion (each row is its own
        sample: pass the products of the sample's own month counts). Steps are capped and the gain left at the end
        is checked."""
        B = P.shape[0]
        d = np.zeros((B, self.k))
        for _ in range(iters):
            f0 = self.gains_from_products(P, ns, d) - target
            f1 = self.gains_from_products(P, ns, d + h) - target
            slope = (f1 - f0) / h
            slope = np.where(np.abs(slope) > 1e-12, slope, -1e-12)
            d = d - np.clip(f0 / slope, -max_step, max_step)
        left = np.abs(self.gains_from_products(P, ns, d) - target).max()
        if not left <= tol:
            raise RuntimeError(f"the within-sample null shift did not converge (gain left {left:.2e})")
        return d

    # ----------------------------------------------------------------------------------------------------------------
    def delta_se(self, C, P=None, ns=None):
        """A per-resample standard error of each gain [B, k], by the delta method on months treated as independent
        draws: the gain is a smooth function of count-weighted means, so its influence on month t is a linear
        combination of that month's features, and se^2 = sum_t c_t * IF_t^2 / ns^2. It tracks the scale of the gain
        on each resample (which is what a studentized bootstrap needs); it ignores serial dependence, so it is not
        offered as a standard error to report."""
        C = np.ascontiguousarray(C, dtype=np.float64)
        if P is None:
            P, ns = self.products(C)
        s = self._s
        B = C.shape[0]

        def grads(sumL, sumD):
            S, cg, rfa, dd = self._sortino_from_sums(sumL, sumD, P[:, s["lf"]], ns)
            ok = dd > 0
            safe = np.where(ok, dd, 1.0)
            aL = np.where(ok, 12.0 * (1.0 + cg) / safe, 0.0)
            mD = np.maximum(sumD, 0.0) / ns
            aD = np.where(ok, -S / (2.0 * np.where(mD > 0, mD, 1.0)), 0.0)
            aF = np.where(ok, -12.0 * (1.0 + rfa) / safe, 0.0)
            return aL, aD, aF

        FLb, FDb = self.F[:, s["Lb"]], self.F[:, s["Db"]]
        FLv, FDv = self.F[:, s["Lv"]], self.F[:, s["Dv"]]
        aLb, aDb, aFb = grads(P[:, s["Lb"]], P[:, s["Db"]])
        aLv, aDv, aFv = grads(P[:, s["Lv"]], P[:, s["Dv"]])
        lf = self.F[:, s["lf"]][:, 0]
        base_cache = {}
        out = np.empty((B, self.k))
        for j in range(self.k):
            bs, vs = self.bcols[j], self.vcols[j]
            key = (bs.start, bs.stop)
            if key not in base_cache:
                base_cache[key] = ((aLb[:, bs] @ FLb[:, bs].T + aDb[:, bs] @ FDb[:, bs].T) / (bs.stop - bs.start),
                                   aFb[:, bs].mean(axis=1))
            base_part, base_kF = base_cache[key]
            IF = (aLv[:, vs] @ FLv[:, vs].T + aDv[:, vs] @ FDv[:, vs].T) / (vs.stop - vs.start) - base_part
            IF += (aFv[:, vs].mean(axis=1) - base_kF)[:, None] * lf[None, :]
            IF -= (C * IF).sum(axis=1, keepdims=True) / ns
            out[:, j] = np.sqrt((C * IF * IF).sum(axis=1)) / ns[:, 0]
        return out


# =====================================================================================================================
# 3. p-values. G: [B, k] resampled gains; g: [k] observed gains. odds = 1 - p.
# =====================================================================================================================
def plain_odds(G):
    """Share of resamples with a gain above 0 (strictly): the project's plain odds."""
    return (np.asarray(G) > 0).mean(axis=0)


def plain_p(G):
    """1 - plain odds: the share of resamples with a gain at or below 0 (the percentile test of 'gain <= 0')."""
    return (np.asarray(G) <= 0).mean(axis=0)


def _ranks(G, upper):
    """Within each column, each resample's rank as a tail share in (0, 1]: lower tail (the share of resamples
    below it, plus itself) or upper tail (the share above it, plus itself). Tied resamples each get the SMALLER
    share. The adjusted p is the share of resamples whose smallest share across the family is at or below the
    setting's own p, so smaller shares make the adjusted p larger: the cautious side. (The first version gave ties
    the larger share and called that cautious; Gemini 4 Neon's outside read of November 27, 2026 caught it. Resampled
    Sortino gains are continuous, so ties do not occur in practice.)"""
    G = np.asarray(G, dtype=np.float64)
    if not np.isfinite(G).all():
        raise ValueError("non-finite resampled gains")
    B, k = G.shape
    Q = np.empty((B, k))
    for j in range(k):
        col = G[:, j]
        srt = np.sort(col)
        if upper:
            Q[:, j] = (B - np.searchsorted(srt, col, side="right") + 1) / B
        else:
            Q[:, j] = (np.searchsorted(srt, col, side="left") + 1) / B
    return Q


def _single_step(stat_null, stat_obs, larger_is_extreme):
    """adjusted p[s] = share of resamples whose most extreme null statistic across the family is at least as extreme
    as setting s's observed statistic."""
    if larger_is_extreme:
        ext = np.sort(stat_null.max(axis=1))
        return (len(ext) - np.searchsorted(ext, stat_obs, side="left")) / len(ext)
    ext = np.sort(stat_null.min(axis=1))
    return np.searchsorted(ext, stat_obs, side="right") / len(ext)


def _step_down(stat_null, stat_obs, larger_is_extreme):
    """Step-down version (Westfall and Young; Romano and Wolf): the most extreme setting is compared with the whole
    family, the next with the family less the first, and so on, with the adjusted p-values kept monotone."""
    k = len(stat_obs)
    order = np.argsort(-stat_obs if larger_is_extreme else stat_obs, kind="mergesort")
    N = stat_null[:, order]
    acc = np.maximum.accumulate(N[:, ::-1], axis=1)[:, ::-1] if larger_is_extreme else \
        np.minimum.accumulate(N[:, ::-1], axis=1)[:, ::-1]
    adj = np.empty(k)
    run = 0.0
    for j in range(k):
        o = stat_obs[order[j]]
        a = float(np.mean(acc[:, j] >= o)) if larger_is_extreme else float(np.mean(acc[:, j] <= o))
        run = max(run, a)
        adj[order[j]] = run
    return adj


def p_bonferroni(G):
    p = plain_p(G)
    return np.minimum(1.0, p * len(p))


def p_holm(G):
    p = plain_p(G)
    k = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(k)
    run = 0.0
    for j, s in enumerate(order):
        run = max(run, min(1.0, (k - j) * p[s]))
        adj[s] = run
    return adj


def p_maxt_mean(G, g, stepdown=False):
    """The Long History Research protocol's formula (November 27, 2026, Part 1), as written: each setting's
    resampled gains are re-centred on their own mean and divided by their standard deviation; a setting's adjusted
    p is the share of resamples whose largest such value across the family reaches the setting's gain over its
    standard deviation."""
    G = np.asarray(G, dtype=np.float64)
    se = G.std(axis=0, ddof=1)
    se = np.where(se > 0, se, np.inf)
    t = (G - G.mean(axis=0)) / se
    z = np.asarray(g) / se
    return (_step_down if stepdown else _single_step)(t, z, True)


def p_maxt_obs(G, g, standardized=True, stepdown=False):
    """The November 12, 2026 method: re-centred on the observed gain; standardized (divided by the standard
    deviation of the resampled gains) or raw (Sortino points)."""
    G = np.asarray(G, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if standardized:
        se = G.std(axis=0, ddof=1)
        se = np.where(se > 0, se, np.inf)
        t, z = (G - g) / se, g / se
    else:
        t, z = G - g, g
    return (_step_down if stepdown else _single_step)(t, z, True)


def p_rank(G, tail="lower", stepdown=False):
    """Rank-based best-of-family adjustment of the plain odds (the 'second reading' of November 27, 2026).

    A setting's own p is its plain p (share of resamples at or below 0). The family's no-effect behaviour is read
    from the resamples themselves, one setting's column at a time turned into ranks, so stretching or squeezing a
    setting's gains changes nothing. tail="lower": a resample's null p for a setting is the share of that setting's
    resamples at or below it (the percentile test's own mirror-image logic). tail="upper": the share at or above it.
    Adjusted p = share of resamples whose smallest null p across the family is at or below the setting's own p.
    For one setting this returns the plain p exactly (floored at 1 / resamples)."""
    G = np.asarray(G, dtype=np.float64)
    Q = _ranks(G, upper=(tail == "upper"))
    p = np.maximum(plain_p(G), 1.0 / G.shape[0])
    return (_step_down if stepdown else _single_step)(Q, p, False)


def p_rank_scaled(G, scale, tail="lower", stepdown=False):
    """The rank-based adjustment with the common stretch taken out first (added November 27, 2026 after Gemini 4
    Neon's outside read predicted, and "Stretch Model Check.py" confirmed, that a stretch shared by every setting
    makes the plain rank adjustment undercount a family of unrelated settings).

    scale: [B] or [B, k], positive: each resample's gains are multiplied by it before the ranks are taken. Because
    the scale is positive, no gain changes sign, so every setting's own p is still its plain p and a family of one
    still returns the plain p exactly. Only the family's shared movement changes. The scale used is the baseline's
    downside deviation on the same resample (SortinoFamily.base_downside_from_products): a gain is roughly a
    difference in return divided by that deviation, so multiplying by it puts the gain back in return units."""
    G = np.asarray(G, dtype=np.float64)
    sc = np.asarray(scale, dtype=np.float64)
    sc = sc[:, None] if sc.ndim == 1 else sc
    if not (np.isfinite(sc).all() and (sc > 0).all()):
        raise ValueError("the scale must be positive and finite")
    Q = _ranks(G * sc, upper=(tail == "upper"))
    p = np.maximum(plain_p(G), 1.0 / G.shape[0])
    return (_step_down if stepdown else _single_step)(Q, p, False)


def p_null_imposed(G0, g, kind="minp", stepdown=False):
    """No-effect condition imposed on the data before resampling. G0: [B, k] resampled gains of the data with each
    setting's gain set to exactly zero by a constant monthly drag (SortinoFamily.gains(C, delta)); g: observed gains.
    kind="single": each setting's own p = share of null resamples at or above its observed gain (no family).
    kind="minp": best-of-family on ranks of the null resamples. kind="maxt": best-of-family on G0 / sd(G0)."""
    G0 = np.asarray(G0, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    B, k = G0.shape
    srt = np.sort(G0, axis=0)
    p = np.array([(B - np.searchsorted(srt[:, j], g[j], side="left")) / B for j in range(k)])
    if kind == "single":
        return p
    if kind == "minp":
        Q = _ranks(G0, upper=True)
        return (_step_down if stepdown else _single_step)(Q, np.maximum(p, 1.0 / B), False)
    if kind == "maxt":
        se = G0.std(axis=0, ddof=1)
        se = np.where(se > 0, se, np.inf)
        return (_step_down if stepdown else _single_step)(G0 / se, g / se, True)
    raise ValueError(kind)


def p_studentized(G, SE, g, se, kind="maxt", stepdown=False):
    """Per-resample studentized bootstrap (the form an outside reviewer recommended on November 27, 2026):
    t*(b, s) = (G(b, s) - g_s) / SE(b, s) against t_s = g_s / se_s, where SE is a standard error computed on each
    resample and se the same estimator on the data. kind="single": no family. kind="maxt": best of family."""
    G = np.asarray(G, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    SEs = np.where(SE > 0, SE, np.inf)
    t = (G - g) / SEs
    z = g / np.where(se > 0, se, np.inf)
    if kind == "single":
        B = G.shape[0]
        srt = np.sort(t, axis=0)
        return np.array([(B - np.searchsorted(srt[:, j], z[j], side="left")) / B for j in range(G.shape[1])])
    return (_step_down if stepdown else _single_step)(t, z, True)


METHODS = ("plain", "bonferroni", "holm", "maxt_mean", "maxt_obs", "maxraw_obs", "rank_lower", "rank_lower_sd",
           "rank_upper", "rank_dd", "rank_dd_sd", "rank_rel", "ni_single", "ni_minp", "ni_minp_sd", "ni_maxt",
           "stud_single", "stud_maxt")


def all_methods(G, g, G0=None, SE=None, se=None, base_dd=None, base_level=None):
    """Every candidate's p-values for one family: dict method -> [k]. Methods that need inputs not given are left
    out. base_dd, base_level: the baseline's downside deviation and Sortino level on each resample ([B] or [B, k])
    for the scaled-rank candidates (rank_rel divides by the level and is skipped if any level is not positive)."""
    out = {
        "plain": plain_p(G),
        "bonferroni": p_bonferroni(G),
        "holm": p_holm(G),
        "maxt_mean": p_maxt_mean(G, g),
        "maxt_obs": p_maxt_obs(G, g, True),
        "maxraw_obs": p_maxt_obs(G, g, False),
        "rank_lower": p_rank(G, "lower"),
        "rank_lower_sd": p_rank(G, "lower", stepdown=True),
        "rank_upper": p_rank(G, "upper"),
    }
    if base_dd is not None:
        out["rank_dd"] = p_rank_scaled(G, base_dd)
        out["rank_dd_sd"] = p_rank_scaled(G, base_dd, stepdown=True)
    if base_level is not None and (np.asarray(base_level) > 0).all():
        out["rank_rel"] = p_rank_scaled(G, 1.0 / np.asarray(base_level, dtype=np.float64))
    if G0 is not None:
        out["ni_single"] = p_null_imposed(G0, g, "single")
        out["ni_minp"] = p_null_imposed(G0, g, "minp")
        out["ni_minp_sd"] = p_null_imposed(G0, g, "minp", stepdown=True)
        out["ni_maxt"] = p_null_imposed(G0, g, "maxt")
    if SE is not None:
        out["stud_single"] = p_studentized(G, SE, g, se, "single")
        out["stud_maxt"] = p_studentized(G, SE, g, se, "maxt")
    return out
