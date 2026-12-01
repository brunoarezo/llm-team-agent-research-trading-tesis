import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (30, 300, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold_bars": (10, 80, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - mean) / std

    # percentil 20 de la desviación típica del spread, calculado con
    # información hasta la barra actual únicamente (expanding, sin mirar
    # al futuro). Se usa como filtro de "hay algo que revertir".
    std_pct20 = std.expanding(min_periods=lookback).quantile(0.20)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_pct20"] = std_pct20
    out["vol_ok"] = std > std_pct20

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    vol_vals = vol_ok.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if vol_vals[i] and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_vals[i] and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1

        if position == 1:
            structural_break = zi > 2.0 * z_entry
            mean_revert = zi >= -z_exit
            time_stop = bars_in_pos >= max_hold_bars
            if mean_revert or time_stop or structural_break:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            structural_break = zi < -2.0 * z_entry
            mean_revert = zi <= z_exit
            time_stop = bars_in_pos >= max_hold_bars
            if mean_revert or time_stop or structural_break:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short