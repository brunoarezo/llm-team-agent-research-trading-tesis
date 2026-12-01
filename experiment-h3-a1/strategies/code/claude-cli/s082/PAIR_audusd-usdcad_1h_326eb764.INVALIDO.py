import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "min_sd": (0.0005, 0.02, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, min_sd, hold_max):
    ra = np.log(df_a["close"])
    rb = np.log(df_b["close"])
    r = ra + rb

    mean_r = r.rolling(window=lookback, min_periods=lookback).mean()
    std_r = r.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    std_r_safe = std_r.where(std_r > 0)

    z = (r - mean_r) / std_r_safe

    out = pd.DataFrame(
        {
            "r": r,
            "mean_r": mean_r,
            "std_r": std_r,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, min_sd, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, min_sd, hold_max)
    z = ind["z"].values
    std_r = ind["std_r"].values
    n = len(z)

    idx = df_a.index
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z[i]
        si = std_r[i]
        valid = not (np.isnan(zi) or np.isnan(si))

        if position == 0:
            if valid and si > min_sd:
                if zi < -entry_z:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zi > entry_z:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            if position == 1:
                if (valid and zi >= 0.0) or bars_in_trade >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_trade = 0
            elif position == -1:
                if (valid and zi <= 0.0) or bars_in_trade >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short