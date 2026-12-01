import numpy as np
import pandas as pd

PARAM_SPACE = {
    "level_n": (10, 60, "int"),
    "retest_win": (2, 10, "int"),
    "pull_frac": (0.3, 2.5, "float"),
    "exp_mult": (2.0, 15.0, "float"),
}


def indicators(df, level_n, retest_win, pull_frac, exp_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    medrango = rango.rolling(window=50, min_periods=50).mean().shift(1)

    techo_s = high.rolling(window=level_n, min_periods=level_n).max().shift(1)

    # Conquista efectiva del techo: cierre por encima del techo vigente en esa barra
    cond_break = (close > techo_s).astype(float)

    # Hubo al menos una conquista entre t-retest_win y t-1
    conquered = (
        cond_break.rolling(window=retest_win, min_periods=1).max().shift(1)
    ).fillna(0.0)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["medrango"] = medrango
    out["techo_s"] = techo_s
    out["cond_break"] = cond_break
    out["conquered"] = conquered
    out["pull_level"] = techo_s - pull_frac * medrango
    return out


def generate_signals(df, level_n, retest_win, pull_frac, exp_mult):
    ind = indicators(df, level_n, retest_win, pull_frac, exp_mult)

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    techo_s = ind["techo_s"].to_numpy(dtype=float)
    medrango = ind["medrango"].to_numpy(dtype=float)
    conquered = ind["conquered"].to_numpy(dtype=float)
    pull_level = ind["pull_level"].to_numpy(dtype=float)

    try:
        hours = df.index.hour.to_numpy()
    except AttributeError:
        hours = np.zeros(len(df), dtype=int)

    n = len(df)

    valid_base = (
        np.isfinite(techo_s)
        & np.isfinite(medrango)
        & np.isfinite(pull_level)
        & (conquered > 0)
    )

    rng_ok = (high > low)
    close_pos_ok = np.zeros(n, dtype=bool)
    denom = high - low
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(denom > 0, (close - low) / np.where(denom > 0, denom, np.nan), np.nan)
    close_pos_ok = rng_ok & (ratio >= 0.5)

    raw_entry = (
        (hours != 0)
        & valid_base
        & (close <= pull_level)
        & close_pos_ok
    )
    raw_entry = np.nan_to_num(raw_entry.astype(float), nan=0.0).astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit_next = False
    entry_idx = -1
    stop_level = 0.0
    nivel = 0.0
    med = 0.0

    for t in range(n):
        if pending_exit_next:
            exits[t] = True
            in_position = False
            pending_exit_next = False
        elif in_position and t > entry_idx:
            cond_a = close[t] < stop_level
            cond_b = close[t] >= (nivel + exp_mult * med)
            cond_c = (t - entry_idx) >= 320
            if cond_a or cond_b or cond_c:
                if hours[t] == 0 and t + 1 < n:
                    pending_exit_next = True
                else:
                    exits[t] = True
                    in_position = False

        if (not in_position) and (not pending_exit_next):
            if raw_entry[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
                stop_level = low[t]
                nivel = techo_s[t]
                med = medrango[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s