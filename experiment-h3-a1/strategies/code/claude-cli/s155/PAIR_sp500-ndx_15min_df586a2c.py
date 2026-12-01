import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 200, "int"),
    "vol_n": (20, 200, "int"),
    "k": (1.0, 4.0, "float"),
    "rev_frac": (0.2, 0.9, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df_a, df_b, n, vol_n, k, rev_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    d = r_b - r_a  # r_ndx - r_sp  (df_a = sp500, df_b = ndx)

    std_d = d.rolling(n, min_periods=n).std()
    std_med = std_d.rolling(vol_n, min_periods=vol_n).median()

    z = d / std_d.replace(0.0, np.nan)

    active = std_d > std_med

    cheap = (d >= k * std_d) & active   # spread barato -> largo (comprar A, vender B)
    expensive = (d <= -k * std_d) & active  # spread caro -> corto (vender A, comprar B)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "d": d,
            "std_d": std_d,
            "std_med": std_med,
            "z": z,
            "active": active,
            "cheap": cheap,
            "expensive": expensive,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n, vol_n, k, rev_frac, hold_max):
    ind = indicators(df_a, df_b, n, vol_n, k, rev_frac, hold_max)
    d = ind["d"]
    cheap = ind["cheap"].fillna(False)
    expensive = ind["expensive"].fillna(False)

    idx = df_a.index
    m = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    d_vals = d.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    entry_i = -1
    d_entry = 0.0
    d_cum = 0.0  # diferencial acumulado desde la entrada

    for i in range(m):
        di = d_vals[i]

        if position == 0:
            if not np.isnan(di) and cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                entry_i = i
                d_entry = di
                d_cum = di
                continue
            elif not np.isnan(di) and expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                entry_i = i
                d_entry = di
                d_cum = di
                continue
        else:
            if not np.isnan(di):
                d_cum += di
            bars_held = i - entry_i

            if position == 1:
                reverted = (d_entry - d_cum) >= rev_frac * abs(d_entry) if d_entry != 0 else False
                if reverted or bars_held >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    entry_i = -1
                    d_entry = 0.0
                    d_cum = 0.0
                    if not np.isnan(di) and expensive_vals[i]:
                        entries_short.iloc[i] = True
                        position = -1
                        entry_i = i
                        d_entry = di
                        d_cum = di
            elif position == -1:
                reverted = (d_cum - d_entry) >= rev_frac * abs(d_entry) if d_entry != 0 else False
                if reverted or bars_held >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    entry_i = -1
                    d_entry = 0.0
                    d_cum = 0.0
                    if not np.isnan(di) and cheap_vals[i]:
                        entries_long.iloc[i] = True
                        position = 1
                        entry_i = i
                        d_entry = di
                        d_cum = di

    return entries_long, exits_long, entries_short, exits_short