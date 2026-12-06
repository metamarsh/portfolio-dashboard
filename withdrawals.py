r"""
withdrawals.py

The arithmetic behind the Backtest Engine's Withdrawals tab (added December 5, 2026). It takes monthly returns
that a backtest has already produced and asks what a starting balance would have done with money going out (or
in) on a schedule. It never runs, reads or changes a backtest: a withdrawal taken at the month-end rebalance does
not change the strategy's percentage returns, so everything here works on those returns after the fact.

Folder of the build and its checks:
C:\Users\tyler\OneDrive\PROJECTS\Strategy Backtesting System\Backtest Engine\Withdrawals Tab 2026-12-05\

Conventions (the same everywhere in this file)
  * Months are whole calendar months. A month's return is earned first; a cashflow, when one is due, comes at
    the month's end, after the return. Monthly cashflows fall on every month, quarterly on every third month of
    the plan and yearly on every twelfth.
  * R is an array [paths, months] of monthly returns. P is the price level [paths, months]: consumer prices at
    the end of each month over consumer prices just before the path's first month, so P is 1.0 at the start.
  * A plan is a dict; see DEFAULT_PLAN. "amount" is dollars per cashflow in the starting month's dollars; "pct"
    is percent of the balance a year.
  * A path "ran out" in the first month it could not pay the whole withdrawal the plan asked for. It pays what
    is left, and the balance is zero from then on. A monthly return at or below -100% counts as -100%: the
    balance goes to zero and never below, and a plan that withdraws ran out in that month (December 6, 2026,
    after the Hermes audit: a return below -100% had made the balance negative and logged fake contributions).
  * Rates are yearly, as a fraction of the starting balance: a monthly $4,000 from $1,000,000 is 0.048.

Every strategy number these functions are applied to is a backtest. NumPy and pandas only; nothing here uses a
graphics card or more than one thread.
"""
import io
import math
import os

import numpy as np
import pandas as pd

FREQ_STEP = {"Monthly": 1, "Quarterly": 3, "Yearly": 12}
MODES = ("withdraw_fixed", "withdraw_pct", "contribute_fixed", "none")
RULES = ("steady", "guardrails", "floor_ceiling")

DEFAULT_PLAN = {
    "start_balance": 1_000_000.0,
    "mode": "withdraw_fixed",       # one of MODES
    "amount": 3_500.0,              # dollars per cashflow, in the starting month's dollars
    "pct": 4.0,                     # percent of the balance a year (mode "withdraw_pct")
    "freq": "Monthly",              # a key of FREQ_STEP
    "inflation_adjusted": True,
    "rule": "steady",               # one of RULES; only "withdraw_fixed" uses the other two
    "gr_band": 0.20,                # guardrails: act when the withdrawal rate drifts this far from where it began
    "gr_step": 0.10,                # guardrails: cut or raise spending by this much
    "gr_skip_raise": True,          # guardrails: no inflation raise after a down year in which prices rose, while the rate is above its start
    "fc_floor": 0.85,               # floor and ceiling: spending never below this share of the first year's
    "fc_ceiling": 1.20,             # floor and ceiling: spending never above this share of the first year's
}

CPI_FILE_NAME = "CPI U Monthly.csv"
CPI_SERIES = "CPIAUCNS"             # CPI for All Urban Consumers, all items, not seasonally adjusted (1982-84 = 100)
CPI_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + CPI_SERIES

# Federal tax drag in points a year, from the November 27, 2026 Tax Drag lane (a backtest; run N1, the default
# settings with IBIT, February 1973 to October 2026, oldest lots sold first, 2026 rates in every year):
# C:\Users\tyler\OneDrive\PROJECTS\Strategy Backtesting System\Basket Research\Long History Research 2026-11-27\10 Tax Drag\Tax Drag 2026-11-27.md
# The benchmark figure is that lane's S&P 500 line, bought once and never sold; the 60/40 and 80/20 lines were
# not measured there and are given the same figure, which flatters them a little (bond interest is taxed more).
TAX_PRESETS = {
    "Tax-free or tax-deferred account": (0.0, 0.0),
    "Taxed account, low bracket": (1.3, 0.0),
    "Taxed account, middle bracket": (2.7, 0.4),
    "Taxed account, high bracket": (4.6, 0.7),
}


# =====================================================================================================================
# 1. Inputs: returns, consumer prices, windows
# =====================================================================================================================
def to_months(index):
    """A PeriodIndex of months from a DatetimeIndex or PeriodIndex."""
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq("M")
    return pd.DatetimeIndex(index).to_period("M")


def drag_returns(r, points_a_year):
    """Monthly returns less a yearly drag in points (1.5 means 1.5 points a year), a twelfth of it each month.
    No month goes below -100%."""
    return np.maximum(np.asarray(r, dtype=float) - float(points_a_year) / 1200.0, -1.0)


def _check_inputs(R, P):
    """Returns and price levels must be finite numbers and price levels above zero (December 6, 2026: a NaN had
    made a path read as lasting, because no comparison with NaN is true)."""
    if not (np.isfinite(R).all() and np.isfinite(P).all()):
        raise ValueError("returns and price levels must be finite")
    if (P <= 0).any():
        raise ValueError("price levels must be positive")


def load_cpi(path):
    """The consumer price level by month: a float Series on a monthly PeriodIndex. The file has a date column
    first and the level second, as FRED's own download does."""
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "date", df.columns[1]: "cpi"})
    df["cpi"] = pd.to_numeric(df["cpi"], errors="coerce")
    df = df.dropna(subset=["cpi"])
    s = pd.Series(df["cpi"].to_numpy(dtype=float), index=pd.to_datetime(df["date"]).dt.to_period("M"))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if len(s) < 24 or (s <= 0).any():
        raise ValueError("the consumer price file is too short or holds a price level of zero or less")
    return s


def refresh_cpi(path, timeout=12):
    """Download the consumer price series from FRED and save it over path, when the download is at least as
    long as the file on disk and agrees with it. Returns (True, a sentence) or (False, why not). Never raises."""
    try:
        import urllib.request
        req = urllib.request.Request(CPI_URL, headers={"User-Agent": "Mozilla/5.0 (withdrawals.py)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        df = pd.read_csv(io.StringIO(raw))
        if df.shape[1] < 2 or len(df) < 600:
            return False, "the download did not look like the monthly price series"
        df = df.iloc[:, :2]
        df.columns = ["Date", CPI_SERIES]
        df[CPI_SERIES] = pd.to_numeric(df[CPI_SERIES], errors="coerce")
        df = df.dropna()
        df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        new = pd.Series(df[CPI_SERIES].to_numpy(dtype=float), index=pd.to_datetime(df["Date"]).dt.to_period("M"))
        if os.path.exists(path):
            old = load_cpi(path)
            if new.index.max() < old.index.max():
                return False, "the download ends before the file on disk does"
            both = old.index.intersection(new.index)
            # FRED revises nothing in this series; a large disagreement means the wrong series came back.
            if len(both) and float(np.max(np.abs(new[both] / old[both] - 1.0))) > 0.02:
                return False, "the download disagrees with the file on disk"
        tmp = path + ".tmp"
        df.to_csv(tmp, index=False, lineterminator="\n")
        os.replace(tmp, path)
        return True, "consumer prices through " + new.index.max().strftime("%B %Y")
    except Exception as exc:  # no network, a changed address, a locked file: the file on disk carries on
        return False, f"{type(exc).__name__}: {exc}"


def price_levels(months, cpi):
    """Consumer prices for a run of months: a float array one longer than months, the month before the first
    one and then each month. A month inside the series with no published figure (October 2025) is filled at the
    even monthly rate across the gap. Months after the last published figure are filled at the average monthly
    rate of the last twelve calendar months (corrected December 5, 2026: it had counted twelve published rows,
    which with October 2025 missing spanned thirteen months). Returns (levels, the number of months filled
    after the last published figure)."""
    months = to_months(months)
    need = pd.period_range(months[0] - 1, months[-1], freq="M")
    if need[0] < cpi.index[0]:
        raise ValueError("consumer prices start in " + cpi.index[0].strftime("%B %Y") + ", after " + need[0].strftime("%B %Y"))
    last = cpi.index[-1]
    full = cpi.reindex(pd.period_range(cpi.index[0], last, freq="M"))
    if full.isna().any():
        full = np.exp(np.log(full).interpolate(limit_area="inside"))
    s = full.reindex(need)
    filled = int((need > last).sum())
    if filled:
        rate = (full[last] / full[last - 12]) ** (1.0 / 12.0)
        for m in need[need > last]:
            s[m] = full[last] * rate ** ((m - last).n)
    if s.isna().any():
        raise ValueError("consumer prices are missing for some months of this run")
    return s.to_numpy(dtype=float), filled


def single_path(r, levels):
    """(R, P) with one path: the whole run. r: monthly returns; levels: price_levels' array for the same months."""
    r = np.asarray(r, dtype=float)
    levels = np.asarray(levels, dtype=float)
    return r[None, :], (levels[1:] / levels[0])[None, :]


def start_windows(r, levels, horizon):
    """(R, P) with one path for every start month that leaves a whole horizon of months: path k starts at month
    k of the run. Returns arrays [starts, horizon]; no paths when the run is shorter than the horizon."""
    r = np.asarray(r, dtype=float)
    levels = np.asarray(levels, dtype=float)
    n, h = len(r), int(horizon)
    if h < 1 or n < h:
        return np.empty((0, max(h, 0))), np.empty((0, max(h, 0)))
    win = np.lib.stride_tricks.sliding_window_view
    R = win(r, h).copy()
    P = win(levels[1:], h) / levels[: n - h + 1, None]
    return R, P


def reshuffled_windows(r_by_series, inflation, horizon, nboot=5000, seed=20261205, block=12, sampler=None):
    """Made-up histories for the reshuffled odds: whole 12-month blocks of the run's own months, drawn with the
    shared block sampler (ae_odds.block_starts and ae_odds.expand_blocks) and laid end to end. Each series and
    the month's inflation are drawn together, so a month keeps its own inflation and every series' return for
    that month. r_by_series: {name: monthly returns}, all the same length; inflation: the same months' rates.
    Returns ({name: R [nboot, horizon]}, P [nboot, horizon], positions [nboot, horizon])."""
    if sampler is None:
        import ae_odds as sampler
    infl = np.asarray(inflation, dtype=float)
    n, h = len(infl), int(horizon)
    if h > n:
        raise ValueError("the horizon is longer than the history to draw from")
    for k, v in r_by_series.items():      # a series one month off would pair every month with the wrong inflation
        if len(v) != n:
            raise ValueError(f"series {k!r} has {len(v)} months, expected {n} (the inflation series' length)")
    rng = np.random.default_rng(seed)
    idx = sampler.expand_blocks(sampler.block_starts(rng, n, int(nboot), block), n, block)[:, :h]
    out = {k: np.asarray(v, dtype=float)[idx] for k, v in r_by_series.items()}
    return out, np.cumprod(1.0 + infl[idx], axis=1), idx


# =====================================================================================================================
# 2. The plan, month by month
# =====================================================================================================================
def simulate_paths(R, P, plan, amount=None):
    """Run a plan down every path. Returns {"bal": balances at each month's end [paths, months], "wd": dollars
    taken out each month (negative when put in), "dep": for each path the month index in which it ran out, or
    -1}. Dollars are the dollars of the day; divide by P for the starting month's dollars. amount, when given,
    replaces plan["amount"] and may differ by path."""
    R = np.atleast_2d(np.asarray(R, dtype=float))
    P = np.atleast_2d(np.asarray(P, dtype=float))
    _check_inputs(R, P)
    K, H = R.shape
    mode = plan.get("mode", "withdraw_fixed")
    if mode not in MODES:
        raise ValueError(f"unknown cashflow type {mode!r}")
    rule = plan.get("rule", "steady") if mode == "withdraw_fixed" else "steady"
    if rule not in RULES:
        raise ValueError(f"unknown spending rule {rule!r}")
    step = FREQ_STEP[plan.get("freq", "Monthly")]
    per_year = 12.0 / step
    b0 = float(plan["start_balance"])
    amt = np.array(np.broadcast_to(np.asarray(plan.get("amount", 0.0) if amount is None else amount, dtype=float),
                                   (K,)), dtype=float)
    pct = float(plan.get("pct", 0.0)) / 100.0
    indexed = bool(plan.get("inflation_adjusted", True))
    band, gstep = float(plan.get("gr_band", 0.20)), float(plan.get("gr_step", 0.10))
    skip_raise = bool(plan.get("gr_skip_raise", True))
    floor, ceiling = float(plan.get("fc_floor", 0.85)), float(plan.get("fc_ceiling", 1.20))
    ones = np.ones(K)
    # Running out means being short by more than rounding: half a cent, or a billionth of the starting balance.
    tol = max(0.005, 1e-9 * abs(b0))
    R_eff = np.maximum(R, -1.0)               # a month can lose everything, never more
    # A plan that withdraws ran out in a month whose return wiped the balance out.
    withdraws = (amt > 0) if mode == "withdraw_fixed" else np.full(K, mode == "withdraw_pct" and pct > 0)

    B = np.full(K, b0)
    bal = np.empty((K, H))
    wd = np.zeros((K, H))
    dep = np.full(K, -1, dtype=np.int64)
    alive = np.ones(K, dtype=bool)
    # The two flexible rules set spending once a year, on the plan's anniversary, and raise it with each month's
    # prices through the year, as steady does (December 5, 2026: they had held it flat in dollars of the day for
    # twelve months, which paid less than steady before any rule acted and flattered them next to it). With the
    # guardrails switched off, guardrails is the steady plan exactly.
    w_year = amt.copy()                       # this plan year's withdrawal per cashflow, at the anniversary's prices
    annual0 = amt * per_year                  # the first year's spending
    rate0 = annual0 / b0                      # the withdrawal rate the plan began at
    p_anniv = ones.copy()                     # the price level at the last anniversary
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(H):
            wiped = alive & withdraws & (B > tol) & (R_eff[:, t] <= -1.0)     # a balance already at zero has nothing to lose
            B = np.maximum(B * (1.0 + R_eff[:, t]), 0.0)
            if wiped.any():
                dep[wiped] = t
                alive = alive & ~wiped
            pt = P[:, t] if indexed else ones
            if (t + 1) % step == 0 and mode != "none":
                if mode == "contribute_fixed":
                    put = amt * pt
                    B = B + put
                    wd[:, t] = -put
                else:
                    if mode == "withdraw_pct":
                        want = B * pct / per_year
                    elif rule == "steady":
                        want = amt * pt
                    else:
                        want = w_year * (pt / p_anniv)          # the year's amount, raised with each month's prices
                    short = alive & (want > B + tol)
                    paid = np.where(alive, np.minimum(want, B), 0.0)
                    B = np.maximum(B - paid, 0.0)
                    wd[:, t] = paid
                    if short.any():
                        dep[short] = t
                        alive = alive & ~short
                        B = np.where(short, 0.0, B)
            bal[:, t] = B
            if rule != "steady" and (t + 1) % 12 == 0 and t + 1 < H:
                safe_b = np.where(B > 0, B, np.nan)
                if rule == "guardrails":
                    proposed = w_year * (pt / p_anniv)            # the inflation raise (none when not adjusted)
                    if skip_raise and indexed:
                        # Skip the raise only when there was one to skip: prices rose over the year (December 6,
                        # 2026: in a year prices fell, as in 2009, holding last year's dollars had raised real
                        # spending instead).
                        yr = np.prod(1.0 + R_eff[:, t - 11:t + 1], axis=1) - 1.0
                        skip = (yr < 0) & (pt > p_anniv) & (proposed * per_year / safe_b > rate0)
                        proposed = np.where(skip, w_year, proposed)
                    rate = proposed * per_year / safe_b
                    cut = rate > rate0 * (1.0 + band)
                    lift = rate < rate0 * (1.0 - band)
                    w_year = np.where(cut, proposed * (1.0 - gstep), np.where(lift, proposed * (1.0 + gstep), proposed))
                else:                                             # floor and ceiling
                    real_b = B / pt
                    spend = np.clip(rate0 * real_b, floor * annual0, ceiling * annual0)
                    w_year = spend * pt / per_year
                p_anniv = pt
    return {"bal": bal, "wd": wd, "dep": dep}


def sustainable_rates(R, P, freq="Monthly", inflation_adjusted=True):
    """For each path, two yearly rates as a fraction of the starting balance, for the steady rule (the same
    dollars every time, raised with inflation when inflation_adjusted):
      swr  the highest rate that lasted the whole path (the balance reaches zero with the last withdrawal);
           Portfolio Visualizer calls its version the safe withdrawal rate.
      pwr  the highest rate that left the starting balance whole after inflation at the path's end (zero when
           the path did not keep up with inflation even with nothing taken out).
    Worked out exactly: the ending balance is a straight line in the amount withdrawn. A path wiped out (a
    month at -100%) before its last cashflow has swr 0, and one wiped out by its end has pwr 0."""
    R = np.atleast_2d(np.asarray(R, dtype=float))
    P = np.atleast_2d(np.asarray(P, dtype=float))
    _check_inputs(R, P)
    K, H = R.shape
    step = FREQ_STEP[freq]
    per_year = 12.0 / step
    if H < step:
        return np.full(K, np.nan), np.full(K, np.nan)
    G = np.cumprod(1.0 + np.maximum(R, -1.0), axis=1)
    sel = np.arange(step - 1, H, step)
    idx = P[:, sel] if inflation_adjusted else np.ones((K, len(sel)))
    wiped_swr = G[:, sel[-1]] <= 0.0
    wiped_pwr = G[:, -1] <= 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.sum(idx / G[:, sel], axis=1)
        swr = np.where(wiped_swr, 0.0, per_year / denom)
        pwr = np.where(wiped_pwr, 0.0, np.maximum(1.0 - P[:, -1] / G[:, -1], 0.0) * per_year / denom)
    return swr, pwr


def max_start_rate(R, P, plan, iters=44, hi=4.0):
    """For each path, the highest starting yearly rate (a fraction of the starting balance) at which a
    "withdraw_fixed" plan never runs out under the plan's own spending rule. Found by halving the gap, every
    path at once. With the steady rule it gives sustainable_rates' swr. The search is only valid for the steady
    and floor_ceiling rules, not guardrails: halving the gap needs a higher starting rate never to last where a
    lower one ran out, and under guardrails it can (a higher rate cuts spending sooner)."""
    R = np.atleast_2d(np.asarray(R, dtype=float))
    P = np.atleast_2d(np.asarray(P, dtype=float))
    K = R.shape[0]
    per_year = 12.0 / FREQ_STEP[plan.get("freq", "Monthly")]
    b0 = float(plan["start_balance"])
    p = dict(plan, mode="withdraw_fixed")
    lo, top = np.zeros(K), np.full(K, float(hi))
    for _ in range(int(iters)):
        mid = 0.5 * (lo + top)
        ok = simulate_paths(R, P, p, amount=mid * b0 / per_year)["dep"] < 0
        lo = np.where(ok, mid, lo)
        top = np.where(ok, top, mid)
    return lo


# =====================================================================================================================
# 3. Reading a result
# =====================================================================================================================
def path_summary(sim, P, k=0):
    """The figures the page shows for one path of a simulate_paths result."""
    bal, wd, dep = sim["bal"][k], sim["wd"][k], int(sim["dep"][k])
    p = np.atleast_2d(P)[k]
    out_ = np.maximum(wd, 0.0)
    in_ = np.maximum(-wd, 0.0)
    return {
        "end": float(bal[-1]), "end_real": float(bal[-1] / p[-1]),
        "withdrawn": float(out_.sum()), "withdrawn_real": float((out_ / p).sum()),
        "contributed": float(in_.sum()), "contributed_real": float((in_ / p).sum()),
        "low_real": float((bal / p).min()), "low_at": int(np.argmin(bal / p)),
        "ran_out": dep,
    }


def yearly_table(months, r, sim, P, start_balance, k=0):
    """One row per calendar year of a path: the balance at the year's start, the year's return, what went out
    and in, inflation, and the balance at the year's end in the dollars of the day and in the starting month's
    dollars. A first or last year can be a part year ("months" says how many)."""
    months = to_months(months)
    bal, wd = sim["bal"][k], sim["wd"][k]
    p = np.atleast_2d(P)[k]
    r = np.asarray(r, dtype=float)
    rows = []
    prev_bal, prev_p = float(start_balance), 1.0
    years = months.year.to_numpy()
    for y in pd.unique(years):
        m = np.flatnonzero(years == y)
        rows.append({
            "year": int(y), "months": int(len(m)),
            "start": prev_bal,
            "return": float(np.prod(1.0 + r[m]) - 1.0),
            "withdrawn": float(np.maximum(wd[m], 0.0).sum()),
            "contributed": float(np.maximum(-wd[m], 0.0).sum()),
            "inflation": float(p[m[-1]] / prev_p - 1.0),
            "end": float(bal[m[-1]]),
            "end_real": float(bal[m[-1]] / p[m[-1]]),
            "spend_real": float((np.maximum(wd[m], 0.0) / p[m]).sum()),
        })
        prev_bal, prev_p = float(bal[m[-1]]), float(p[m[-1]])
    return pd.DataFrame(rows)


def plan_year_spending(sim, P):
    """Spending in each whole plan year (twelve months from the path's start), in the starting month's
    dollars: an array [paths, whole years]."""
    wd = np.maximum(sim["wd"], 0.0) / np.atleast_2d(P)
    K, H = wd.shape
    y = H // 12
    return wd[:, : y * 12].reshape(K, y, 12).sum(axis=2)


def survival(sim):
    """The share of paths that never ran out, and how many paths there were."""
    dep = np.asarray(sim["dep"])
    return (float(np.mean(dep < 0)) if len(dep) else float("nan")), int(len(dep))


def fan(sim, P, qs=(5, 25, 50, 75, 95)):
    """Percentiles across paths of the balance in the starting month's dollars, month by month: {q: [months]}."""
    real = sim["bal"] / np.atleast_2d(P)
    if not len(real):
        return {q: np.array([]) for q in qs}
    pc = np.percentile(real, qs, axis=0)
    return {q: pc[i] for i, q in enumerate(qs)}


def money(v, cents=False):
    """$1,234,567 (or -$1,234 for a negative amount); "N/A" for a missing one."""
    if v is None or not np.isfinite(v):
        return "N/A"
    s = f"{abs(v):,.2f}" if cents else f"{abs(v):,.0f}"
    return ("-$" if v < 0 and float(s.replace(",", "")) != 0 else "$") + s


def short_money(v):
    """$1.23M, $456K, $789: for tiles and chart labels."""
    if v is None or not np.isfinite(v):
        return "N/A"
    a = abs(v)
    if a >= 999_500_000:
        s = f"${a / 1e9:.2f}B"
    elif a >= 999_500:
        s = f"${a / 1e6:.2f}M"
    elif a >= 10_000:
        s = f"${a / 1e3:.0f}K"
    else:
        s = f"${a:,.0f}"
    return ("-" if v < 0 and s != "$0" else "") + s      # never "-$0" (December 6, 2026)
