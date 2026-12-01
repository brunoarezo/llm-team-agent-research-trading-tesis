import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (40, 120, "int"),
    "z_in": (1.5, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
    "hold_max": (12, 36, "int"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean_spread = spread.rolling(window=n_z, min_periods=n_z).mean()
    std_spread = spread.rolling(window=n_z, min_periods=n_z).std()

    z = (spread - mean_spread) / std_spread

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["z"] = z

    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max)
    z = ind["z"]
    std_spread = ind["std_spread"]

    idx = df_a.index

    # Sesión de contado estadounidense: 13:30-20:00 UTC (09:30-16:00 ET, sin DST).
    # Se usa como filtro conservador de horario; no depende de información futura.
    hour = idx.hour
    minute = idx.minute
    minutes_of_day = hour * 60 + minute
    session_start = 13 * 60 + 30
    session_end = 20 * 60
    in_session = pd.Series(
        (minutes_of_day >= session_start) & (minutes_of_day < session_end),
        index=idx,
    )

    valid = z.notna() & std_spread.notna() & (std_spread > 0) & in_session

    z_prev = z.shift(1)
    valid_prev = valid.shift(1).fillna(False)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.values
    z_prev_vals = z_prev.values
    valid_vals = valid.values
    valid_prev_vals = valid_prev.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = z_prev_vals[i]
        ok = valid_vals[i]
        ok_prev = valid_prev_vals[i]

        cross_up_entry = ok and ok_prev and not np.isnan(zi) and not np.isnan(zpi) and (zpi <= z_in) and (zi > z_in)
        cross_down_entry = ok and ok_prev and not np.isnan(zi) and not np.isnan(zpi) and (zpi >= -z_in) and (zi < -z_in)

        if position == 0:
            if cross_down_entry:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 1
            elif cross_up_entry:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 1
        elif position == 1:
            bars_in_pos += 1
            revert = (not np.isnan(zi)) and (abs(zi) < z_out)
            timeout = bars_in_pos >= hold_max
            if revert or timeout:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            revert = (not np.isnan(zi)) and (abs(zi) < z_out)
            timeout = bars_in_pos >= hold_max
            if revert or timeout:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto