import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (30, 250, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "max_bars": (10, 100, "int"),
    "z_stop": (2.5, 6.0, "float"),
}


def _build_indicators(df_a, df_b, ma_len):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    spread = np.log(close_a) - np.log(close_b)
    ma = spread.rolling(window=ma_len, min_periods=ma_len).mean()
    sd = spread.rolling(window=ma_len, min_periods=ma_len).std(ddof=0)
    sd_safe = sd.replace(0.0, np.nan)
    z = (spread - ma) / sd_safe

    hours = pd.Series(idx.hour, index=idx)
    session = ((hours >= 8) & (hours < 17)).astype(int)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["ma"] = ma
    out["std"] = sd
    out["z"] = z
    out["session"] = session
    return out


def indicators(df_a, df_b, ma_len, z_in, z_out, max_bars, z_stop):
    return _build_indicators(df_a, df_b, ma_len)


def generate_signals(df_a, df_b, ma_len, z_in, z_out, max_bars, z_stop):
    ind = _build_indicators(df_a, df_b, ma_len)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    session = ind["session"].to_numpy()

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(1, n):
        z_prev = z[i - 1]
        z_curr = z[i]

        if np.isnan(z_prev) or np.isnan(z_curr):
            continue

        if position == 0:
            if session[i] and z_prev >= -z_in and z_curr < -z_in:
                entries_long_arr[i] = True
                position = 1
                entry_bar = i
            elif session[i] and z_prev <= z_in and z_curr > z_in:
                entries_short_arr[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            cross_back = (z_prev < -z_out) and (z_curr >= -z_out)
            stopped = abs(z_curr) >= z_stop
            timed_out = bars_held >= max_bars
            if cross_back or stopped or timed_out:
                exits_long_arr[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_held = i - entry_bar
            cross_back = (z_prev > z_out) and (z_curr <= z_out)
            stopped = abs(z_curr) >= z_stop
            timed_out = bars_held >= max_bars
            if cross_back or stopped or timed_out:
                exits_short_arr[i] = True
                position = 0
                entry_bar = -1

    entries_long = pd.Series(entries_long_arr, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long_arr, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short_arr, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short_arr, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short