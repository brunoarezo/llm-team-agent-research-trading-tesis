import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["open_a"] = df_a["open"]
    out["close_a"] = df_a["close"]
    out["open_b"] = df_b["open"]
    out["close_b"] = df_b["close"]

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    zscore = ind["zscore"]

    index = df_a.index
    n = len(index)

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    # Confirmación de reversión propia: cierre vs apertura de cada pata,
    # usando solo la barra actual (ya cerrada en el momento de evaluar).
    up_a = df_a["close"] > df_a["open"]
    down_a = df_a["close"] < df_a["open"]
    up_b = df_b["close"] > df_b["open"]
    down_b = df_b["close"] < df_b["open"]

    # Confirmación: el spread deja de ampliarse. Para el largo del spread
    # (barato, z muy negativo) queremos que A suba o B baje (o ambos).
    confirm_long = up_a | down_b
    # Para el corto del spread (caro, z muy positivo) queremos que A baje o B suba.
    confirm_short = down_a | up_b

    z_vals = zscore.to_numpy()
    confirm_long_vals = confirm_long.to_numpy()
    confirm_short_vals = confirm_short.to_numpy()

    entries_long_vals = np.zeros(n, dtype=bool)
    exits_long_vals = np.zeros(n, dtype=bool)
    entries_short_vals = np.zeros(n, dtype=bool)
    exits_short_vals = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if z <= -entry_z and confirm_long_vals[i]:
                entries_long_vals[i] = True
                position = 1
                bars_in_pos = 0
            elif z >= entry_z and confirm_short_vals[i]:
                entries_short_vals[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            revert = abs(z) <= exit_z
            timeout = bars_in_pos >= hold_max

            if position == 1 and (revert or timeout):
                exits_long_vals[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (revert or timeout):
                exits_short_vals[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_vals, index=index)
    exits_long = pd.Series(exits_long_vals, index=index)
    entries_short = pd.Series(entries_short_vals, index=index)
    exits_short = pd.Series(exits_short_vals, index=index)

    return entries_long, exits_long, entries_short, exits_short