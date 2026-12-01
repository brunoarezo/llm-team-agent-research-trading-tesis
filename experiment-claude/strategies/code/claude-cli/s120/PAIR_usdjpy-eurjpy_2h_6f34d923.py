import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _log_spread(df_a, df_b):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.union(close_b.index)
    close_a = close_a.reindex(idx).ffill()
    close_b = close_b.reindex(idx).ffill()
    return np.log(close_a / close_b), idx


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    spread, idx = _log_spread(df_a, df_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - media) / desvio.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["entry_z_level"] = entry_z
    out["exit_z_level"] = exit_z

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    zscore = ind["zscore"]
    idx = zscore.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            # sin dato valido: mantener estado, no emitir señales nuevas
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if z < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(z) < exit_z or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(z) < exit_z or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto