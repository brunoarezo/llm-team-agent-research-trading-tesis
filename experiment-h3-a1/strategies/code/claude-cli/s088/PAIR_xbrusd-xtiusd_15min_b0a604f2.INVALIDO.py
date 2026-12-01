import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "anchor_bars": (20, 200, "int"),
    "vol_bars": (10, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _core(df_a, df_b, anchor_bars, vol_bars, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    # Log-ratio del spread (barras cerradas, sin adelanto de información)
    log_ratio = np.log(close_a) - np.log(close_b)

    # Ancla: mediana móvil del log-ratio sobre las últimas anchor_bars barras cerradas
    anchor = log_ratio.rolling(window=anchor_bars, min_periods=anchor_bars).median()

    # Desviación respecto al ancla
    desviacion = log_ratio - anchor

    # Escala: volatilidad de las diferencias primeras del log-ratio, ajustada por el tamaño del ancla
    diffs = log_ratio.diff()
    vol = diffs.rolling(window=vol_bars, min_periods=vol_bars).std()
    escala = vol * math.sqrt(anchor_bars)

    # z-score del spread respecto a su propio ruido reciente
    with np.errstate(divide="ignore", invalid="ignore"):
        z = desviacion / escala
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "anchor": anchor,
            "desviacion": desviacion,
            "escala": escala,
            "z": z,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, anchor_bars, vol_bars, entry_z, exit_z, hold_max):
    return _core(df_a, df_b, anchor_bars, vol_bars, entry_z, exit_z, hold_max)


def generate_signals(df_a, df_b, anchor_bars, vol_bars, entry_z, exit_z, hold_max):
    ind = _core(df_a, df_b, anchor_bars, vol_bars, entry_z, exit_z, hold_max)
    idx = ind.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    d_vals = ind["desviacion"].to_numpy()
    s_vals = ind["escala"].to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        di = d_vals[i]
        si = s_vals[i]

        if np.isnan(di) or np.isnan(si) or si <= 0:
            continue

        if position == 0:
            if di < -entry_z * si:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif di > entry_z * si:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(di) < exit_z * si or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(di) < exit_z * si or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto