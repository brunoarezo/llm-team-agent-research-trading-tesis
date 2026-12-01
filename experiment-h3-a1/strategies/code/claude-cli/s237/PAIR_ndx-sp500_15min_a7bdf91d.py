import pandas as pd

PARAM_SPACE = {
    "beta_ref": (0.8, 2.0, "float"),
    "k_mov": (0.3, 3.0, "float"),
    "k_d": (0.3, 3.0, "float"),
    "conv_frac": (0.2, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}

_ATR_WINDOW = 14


def indicators(df_a, df_b, beta_ref, k_mov, k_d, conv_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_nq = close_a.pct_change()
    r_sp = close_b.pct_change()
    d = r_nq - beta_ref * r_sp

    high_b = df_b["high"]
    low_b = df_b["low"]
    prev_close_b = close_b.shift(1)

    tr = pd.concat(
        [
            (high_b - low_b),
            (high_b - prev_close_b).abs(),
            (low_b - prev_close_b).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=_ATR_WINDOW, min_periods=_ATR_WINDOW).mean()
    atr_pct = atr / close_b

    mov_threshold = k_mov * atr_pct
    d_threshold = k_d * atr_pct

    mov_ok = r_sp.abs() > mov_threshold
    cheap_raw = mov_ok & (d < -d_threshold)
    expensive_raw = mov_ok & (d > d_threshold)

    out = pd.DataFrame(index=df_b.index)
    out["r_sp"] = r_sp
    out["r_nq"] = r_nq
    out["d"] = d
    out["atr_pct"] = atr_pct
    out["mov_threshold"] = mov_threshold
    out["d_threshold"] = d_threshold
    out["cheap_raw"] = cheap_raw
    out["expensive_raw"] = expensive_raw
    return out


def generate_signals(df_a, df_b, beta_ref, k_mov, k_d, conv_frac, hold_max):
    ind = indicators(df_a, df_b, beta_ref, k_mov, k_d, conv_frac, hold_max)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    d = ind["d"]
    cheap_raw = ind["cheap_raw"]
    expensive_raw = ind["expensive_raw"]

    hold_max_int = int(hold_max)

    pos = 0
    entry_d = 0.0
    bars_held = 0
    cum_recovery = 0.0

    for t in idx:
        d_t = d.loc[t]

        if pos == 0:
            if bool(cheap_raw.loc[t]):
                entries_long.loc[t] = True
                pos = 1
                entry_d = d_t
                bars_held = 0
                cum_recovery = 0.0
            elif bool(expensive_raw.loc[t]):
                entries_short.loc[t] = True
                pos = -1
                entry_d = d_t
                bars_held = 0
                cum_recovery = 0.0
        else:
            bars_held += 1
            if not pd.isna(d_t):
                cum_recovery += d_t

            converged = False
            if pos == 1:
                if cum_recovery >= conv_frac * abs(entry_d):
                    converged = True
            else:
                if cum_recovery <= -conv_frac * entry_d:
                    converged = True

            if converged or bars_held >= hold_max_int:
                if pos == 1:
                    exits_long.loc[t] = True
                else:
                    exits_short.loc[t] = True
                pos = 0
                entry_d = 0.0
                bars_held = 0
                cum_recovery = 0.0

    return entries_long, exits_long, entries_short, exits_short