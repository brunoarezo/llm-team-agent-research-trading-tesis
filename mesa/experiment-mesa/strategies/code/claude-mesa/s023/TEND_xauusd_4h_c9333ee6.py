import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (10, 50, "int"),
    "q": (0.4, 1.4, "float"),
    "hold_mult": (0.1, 0.6, "float"),
}


def _session_hour(index):
    # Hora de broker: se asume que el index.hour ya refleja la hora del broker.
    return index.hour


def indicators(df, k, q, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atrp = tr.rolling(window=30, min_periods=30).mean() / close

    r = close.pct_change()

    hour = pd.Series(_session_hour(df.index), index=df.index)
    is_liquid = hour.isin([12, 16, 20])
    is_midnight = hour.eq(0)

    r_liq = r.where(is_liquid, 0.0)

    s_tot = r.rolling(window=k, min_periods=k).sum()
    s_liq = s_tot_liq = r_liq.rolling(window=k, min_periods=k).sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(s_tot.abs() > 1e-12, s_liq / s_tot, np.nan)
    ratio = pd.Series(ratio, index=df.index)

    exit_window = max(2, round(k / 4))
    s_liq_recent = r_liq.rolling(window=exit_window, min_periods=exit_window).sum()

    hold_bars = max(2, min(round(hold_mult * k), k))

    out = pd.DataFrame(index=df.index)
    out["atrp"] = atrp
    out["r"] = r
    out["s_tot"] = s_tot
    out["s_liq"] = s_liq
    out["ratio"] = ratio
    out["is_liquid_hour"] = is_liquid
    out["is_midnight"] = is_midnight
    out["s_liq_recent"] = s_liq_recent
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, k, q, hold_mult):
    ind = indicators(df, k, q, hold_mult)
    n = len(df)

    atrp = ind["atrp"]
    s_tot = ind["s_tot"]
    ratio = ind["ratio"]
    is_liquid = ind["is_liquid_hour"]
    is_midnight = ind["is_midnight"]
    s_liq_recent = ind["s_liq_recent"]
    hold_bars = int(ind["hold_bars"].iloc[0]) if n > 0 else 2

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = (
        is_liquid
        & atrp.notna()
        & s_tot.notna()
        & ratio.notna()
        & (s_tot >= 0.3 * atrp)
        & (ratio >= q)
    )

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        if pending_exit:
            if is_midnight.iloc[i]:
                # posterga al siguiente cierre operable
                pass
            else:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                pending_exit = False
                continue

        if in_position:
            bars_since_entry = i - entry_idx
            cond_time = bars_since_entry >= hold_bars

            s_recent_val = s_liq_recent.iloc[i]
            cond_liq_fail = bool(s_recent_val < 0) if pd.notna(s_recent_val) else False

            should_exit = cond_time or cond_liq_fail
            if should_exit:
                if is_midnight.iloc[i]:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
            continue

        if (not in_position) and bool(valid.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            entry_idx = i

    return entries, exits