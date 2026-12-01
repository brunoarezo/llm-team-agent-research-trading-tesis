import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_len": (10, 100, "int"),
    "vol_len": (10, 100, "int"),
    "k": (1.0, 3.0, "float"),
    "stop_k": (3.0, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ma_len, vol_len, k, stop_k, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    ma = r.rolling(window=ma_len, min_periods=ma_len).mean()
    d = r - ma

    dr = r.diff()
    vol = dr.rolling(window=vol_len, min_periods=vol_len).std()
    s = vol * np.sqrt(ma_len)

    out = pd.DataFrame(
        {
            "r": r,
            "ma": ma,
            "d": d,
            "s": s,
            "upper_entry": k * s,
            "lower_entry": -k * s,
            "upper_stop": stop_k * s,
            "lower_stop": -stop_k * s,
        },
        index=idx,
    )
    # hold_max no altera el valor continuo del spread, solo el criterio de
    # salida temporal usado en generate_signals; se declara aquí para
    # mantener la firma idéntica a PARAM_SPACE.
    _ = hold_max
    return out


def generate_signals(df_a, df_b, ma_len, vol_len, k, stop_k, hold_max):
    ind = indicators(df_a, df_b, ma_len, vol_len, k, stop_k, hold_max)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    d = ind["d"].to_numpy()
    s = ind["s"].to_numpy()
    valid = ~(np.isnan(d) | np.isnan(s))

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0
    prev_d = np.nan

    for i in range(len(idx)):
        if not valid[i]:
            prev_d = d[i]
            continue

        di = d[i]
        si = s[i]
        upper_entry = k * si
        lower_entry = -k * si
        stop_band = stop_k * si

        if state == 0:
            if di < lower_entry:
                entries_long.iloc[i] = True
                state = 1
                bars_held = 0
            elif di > upper_entry:
                entries_short.iloc[i] = True
                state = -1
                bars_held = 0

        elif state == 1:
            crossed = (not np.isnan(prev_d)) and prev_d < 0.0 and di >= 0.0
            blown = abs(di) > stop_band
            timed_out = bars_held >= hold_max
            if crossed or blown or timed_out:
                exits_long.iloc[i] = True
                state = 0
                bars_held = 0
            else:
                bars_held += 1

        elif state == -1:
            crossed = (not np.isnan(prev_d)) and prev_d > 0.0 and di <= 0.0
            blown = abs(di) > stop_band
            timed_out = bars_held >= hold_max
            if crossed or blown or timed_out:
                exits_short.iloc[i] = True
                state = 0
                bars_held = 0
            else:
                bars_held += 1

        prev_d = di

    return entries_long, exits_long, entries_short, exits_short