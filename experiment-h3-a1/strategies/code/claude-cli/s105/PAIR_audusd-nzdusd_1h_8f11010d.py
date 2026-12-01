import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 500, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "vol_min": (0.0005, 0.01, "float"),
    "hold_max": (24, 300, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, vol_min, hold_max):
    # r = log(audusd) - log(nzdusd), usando cierres de barras cerradas
    r = np.log(df_a["close"]) - np.log(df_b["close"])

    mean_r = r.rolling(window=lookback, min_periods=lookback).mean()
    std_r = r.rolling(window=lookback, min_periods=lookback).std()

    z = (r - mean_r) / std_r
    vol_ok = (std_r > vol_min).astype(float)

    out = pd.DataFrame(
        {
            "r": r,
            "mean_r": mean_r,
            "std_r": std_r,
            "z": z,
            "vol_ok": vol_ok,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, vol_min, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, vol_min, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_ok"] > 0.5

    idx = z.index
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            # Spread barato: comprar audusd / vender nzdusd
            if vi and zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # Spread caro: vender audusd / comprar nzdusd
            elif vi and zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi > -exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi < exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short