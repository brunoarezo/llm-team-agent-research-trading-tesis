import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "z_window": (10, 100, "int"),
    "z_entry": (1.0, 4.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}

# Ventanas fijas del filtro de actividad (parte del diseño de la idea, no libres)
_ACT_SHORT_WIN = 5
_ACT_LONG_WIN = 40


def indicators(df_a, df_b, z_window, z_entry, z_exit, vol_mult, hold_max):
    idx = df_a.index

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(z_window, min_periods=z_window).mean()
    spread_std = spread.rolling(z_window, min_periods=z_window).std()
    zscore = (spread - spread_mean) / spread_std

    range_a = df_a["high"] - df_a["low"]
    range_a_ma_short = range_a.rolling(_ACT_SHORT_WIN, min_periods=_ACT_SHORT_WIN).mean()
    range_a_ma_long = range_a.rolling(_ACT_LONG_WIN, min_periods=_ACT_LONG_WIN).mean()
    activity_ratio = range_a_ma_short / range_a_ma_long

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["range_a"] = range_a
    out["range_a_ma_short"] = range_a_ma_short
    out["range_a_ma_long"] = range_a_ma_long
    out["activity_ratio"] = activity_ratio
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, vol_mult, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, vol_mult, hold_max)
    idx = df_a.index
    n = len(idx)

    z = ind["zscore"].to_numpy()
    activity = ind["activity_ratio"].to_numpy()

    z_ok = ~np.isnan(z)
    act_ok = ~np.isnan(activity) & (activity > vol_mult)

    raw_cheap = z_ok & act_ok & (z < -z_entry)     # spread barato -> largo spread
    raw_expensive = z_ok & act_ok & (z > z_entry)  # spread caro -> corto spread

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        z_valid = not math.isnan(zi) if zi is not None else False

        if position == 1:
            bars_in_pos += 1
            reverted = z_valid and abs(zi) < z_exit
            timed_out = bars_in_pos >= hold_max
            if reverted or timed_out:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            reverted = z_valid and abs(zi) < z_exit
            timed_out = bars_in_pos >= hold_max
            if reverted or timed_out:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_cheap[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_expensive[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto