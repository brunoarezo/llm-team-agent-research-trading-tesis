import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (6, 60, "int"),
}


def _spread_z(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    sma_log_a = log_a.rolling(lookback).mean()
    sma_log_b = log_b.rolling(lookback).mean()

    norm_a = log_a - sma_log_a
    norm_b = log_b - sma_log_b

    spread = norm_a - norm_b

    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    return spread, spread_mean, spread_std, z


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    spread, spread_mean, spread_std, z = _spread_z(df_a, df_b, lookback)

    # Todo se calcula con datos cerrados hasta la barra anterior:
    # el spread/z de la barra actual se conoce al cierre, pero las señales
    # (en generate_signals) se decidirán sobre el z de la barra previa.
    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).rolling(lookback).mean()
    out["norm_b"] = np.log(df_b["close"]) - np.log(df_b["close"]).rolling(lookback).mean()
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    _, _, _, z = _spread_z(df_a, df_b, lookback)

    # Usar el z-score de la barra anterior: nada de información de la barra actual.
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z_prev.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if math.isnan(zv):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zv < -entry_z:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > entry_z:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zv) < exit_z or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zv) < exit_z or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits