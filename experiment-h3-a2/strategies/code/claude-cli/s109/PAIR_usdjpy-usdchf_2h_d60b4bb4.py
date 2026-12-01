import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    mean_s = s.rolling(lookback).mean()
    std_s = s.rolling(lookback).std()
    z = (s - mean_s) / std_s

    # volatilidad realizada del spread en las últimas 10 barras
    vol10 = s.diff().rolling(10).std()
    vol_median = vol10.rolling(lookback).median()
    vol_ratio = vol10 / vol_median

    out = pd.DataFrame(
        {
            "spread": s,
            "mean": mean_s,
            "std": std_s,
            "z": z,
            "vol10": vol10,
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, vol_cap, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, vol_cap, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]
    vol_ok = vol_ratio <= vol_cap  # NaN -> False automáticamente

    exit_z = 0.4
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    vol_ok_vals = vol_ok.values

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if vol_ok_vals[i]:
                if zi < -entry_z:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short