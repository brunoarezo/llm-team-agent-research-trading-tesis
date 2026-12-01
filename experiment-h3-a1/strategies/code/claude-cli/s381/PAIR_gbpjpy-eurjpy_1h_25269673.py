import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (3, 24, "int"),
    "n_vol": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "hold_max": (4, 24, "int"),
}


def _session_mask(index):
    # Ventana fija de apertura europea: 06:00-09:00 hora del índice (barras 1h).
    # Ancho fijo de 3 horas tras el cierre de la sesión asiática.
    hours = index.hour
    return (hours >= 6) & (hours < 9)


def _compute_z(df_a, df_b, n_ret, n_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index].sort_index()
    close_b = close_b.loc[common_index].sort_index()

    ret_a = close_a.pct_change(n_ret)
    ret_b = close_b.pct_change(n_ret)

    d = ret_a - ret_b
    s = d.rolling(window=n_vol, min_periods=n_vol).std()

    z = d / s
    z = z.replace([np.inf, -np.inf], np.nan)

    return d, s, z, common_index


def indicators(df_a, df_b, n_ret, n_vol, z_in, z_out, hold_max):
    d, s, z, common_index = _compute_z(df_a, df_b, n_ret, n_vol)

    session = pd.Series(_session_mask(common_index), index=common_index)

    out = pd.DataFrame(index=common_index)
    out["d"] = d
    out["s"] = s
    out["z"] = z
    out["in_session"] = session

    return out


def generate_signals(df_a, df_b, n_ret, n_vol, z_in, z_out, hold_max):
    d, s, z, common_index = _compute_z(df_a, df_b, n_ret, n_vol)
    session = pd.Series(_session_mask(common_index), index=common_index)

    n = len(common_index)
    entradas_largo = pd.Series(False, index=common_index)
    salidas_largo = pd.Series(False, index=common_index)
    entradas_corto = pd.Series(False, index=common_index)
    salidas_corto = pd.Series(False, index=common_index)

    z_vals = z.values
    session_vals = session.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not (isinstance(zi, float) and math.isnan(zi))

        if position != 0:
            bars_in_position += 1
            exit_by_z = valid and abs(zi) < z_out
            exit_by_time = bars_in_position >= hold_max
            if exit_by_z or exit_by_time:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_position = 0
                continue

        if position == 0 and valid and session_vals[i]:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto