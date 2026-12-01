import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (60, 400, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (30, 300, "int"),
}


def _spread_stats(df_a, df_b, ma_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = (log_a - log_b).reindex(df_a.index)
    ma = s.rolling(window=ma_n, min_periods=ma_n).mean()
    sd = s.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)
    z = (s - ma) / sd.replace(0.0, np.nan)
    return s, ma, sd, z


def indicators(df_a, df_b, ma_n, entry_z, exit_z, hold_max):
    s, ma, sd, z = _spread_stats(df_a, df_b, ma_n)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["ma"] = ma
    out["sd"] = sd
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ma_n, entry_z, exit_z, hold_max):
    _, _, _, z = _spread_stats(df_a, df_b, ma_n)
    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if math.isnan(zv):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zv < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = abs(zv) <= exit_z or bars_in_pos >= hold_max
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short