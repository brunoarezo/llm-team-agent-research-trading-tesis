import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (6, 25, "int"),
    "eff_rel_max": (0.35, 0.95, "float"),
    "hold": (8, 18, "int"),
}


def indicators(df, N, eff_rel_max, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # ATR de la base: ATR(N) calculado sobre la base de N barras que terminan en t-1,
    # es decir rolling de N sobre tr, tomado con shift(1) para no usar la barra t.
    atrb = tr.rolling(window=N, min_periods=N).mean().shift(1)

    # Rango neto de la base (N barras que terminan en t-1): |close[t-1] - close[t-1-N]|
    net_move = (close.shift(1) - close.shift(1 + N)).abs()

    # Camino recorrido dentro de la base: suma de |close[i]-close[i-1]| sobre esas N barras
    abs_diff = close.diff().abs()
    path_len = abs_diff.shift(1).rolling(window=N, min_periods=N).sum()

    eff = net_move / path_len.replace(0, np.nan)
    eff_rel = eff * math.sqrt(N)

    base_high = close.shift(1).rolling(window=N, min_periods=N).max()

    out = pd.DataFrame(index=df.index)
    out["atrb"] = atrb
    out["net_move"] = net_move
    out["path_len"] = path_len
    out["eff"] = eff
    out["eff_rel"] = eff_rel
    out["base_high"] = base_high
    out["breakout_level"] = base_high + 0.05 * atrb
    return out


def generate_signals(df, N, eff_rel_max, hold):
    close = df["close"]
    ind = indicators(df, N, eff_rel_max, hold)

    eff_rel = ind["eff_rel"]
    breakout_level = ind["breakout_level"]
    atrb = ind["atrb"]

    valid = eff_rel.notna() & breakout_level.notna() & atrb.notna()

    cond_eff = eff_rel <= eff_rel_max
    cond_breakout = close > breakout_level

    entries_raw = valid & cond_eff & cond_breakout

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_raw_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    atrb_arr = atrb.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atrb = np.nan

    HOLD_CAP = 18
    hold_eff = min(int(hold), HOLD_CAP)

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            stop_hit = close_arr[t] < entry_price - 2.0 * entry_atrb
            time_hit = bars_held >= hold_eff
            if stop_hit or time_hit:
                exits.iloc[t] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atrb = np.nan
            continue

        if entries_raw_arr[t]:
            entries.iloc[t] = True
            in_position = True
            entry_idx = t
            entry_price = close_arr[t]
            entry_atrb = atrb_arr[t]

    return entries, exits