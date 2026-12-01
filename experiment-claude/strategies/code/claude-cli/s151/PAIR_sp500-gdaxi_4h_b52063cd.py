import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "min_vol_pct": (10.0, 90.0, "float"),
    "hold_max": (10, 80, "int"),
}

# Ventana fija (en barras) sobre la que se mide el percentil de volatilidad
# del residuo. No es un parámetro libre: es parte del diseño (comparar la
# volatilidad actual del spread contra su propio historial reciente).
_VOL_HIST = 400


def _common_index(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return idx.sort_values()


def _pct_rank(x):
    # Percentil causal: posición del valor actual (última barra de la
    # ventana) dentro de los valores ya observados en esa misma ventana.
    current = x[-1]
    if np.isnan(current):
        return np.nan
    finite = x[~np.isnan(x)]
    if finite.size == 0:
        return np.nan
    return float((finite <= current).sum()) / finite.size * 100.0


def indicators(df_a, df_b, lookback_n, z_entrada, z_salida, min_vol_pct, hold_max):
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)

    roll_mean = log_ratio.rolling(window=lookback_n, min_periods=lookback_n).mean()
    roll_std = log_ratio.rolling(window=lookback_n, min_periods=lookback_n).std(ddof=0)

    zscore = (log_ratio - roll_mean) / roll_std.replace(0.0, np.nan)

    min_periods_vol = int(min(_VOL_HIST, max(lookback_n, 30)))
    vol_pctrank = roll_std.rolling(window=_VOL_HIST, min_periods=min_periods_vol).apply(
        _pct_rank, raw=True
    )

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "zscore": zscore,
            "vol_pctrank": vol_pctrank,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback_n, z_entrada, z_salida, min_vol_pct, hold_max):
    ind = indicators(df_a, df_b, lookback_n, z_entrada, z_salida, min_vol_pct, hold_max)
    idx = ind.index

    z = ind["zscore"].to_numpy()
    vol_pr = ind["vol_pctrank"].to_numpy()
    valid = ~np.isnan(z) & ~np.isnan(vol_pr)
    vol_ok = valid & (vol_pr >= min_vol_pct)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0: plano, 1: largo el spread, -1: corto el spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            if state != 0:
                bars_in_pos += 1
            continue

        zi = z[i]

        if state == 0:
            if vol_ok[i] and zi < -z_entrada:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif vol_ok[i] and zi > z_entrada:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if abs(zi) < z_salida or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0
        else:  # state == -1
            bars_in_pos += 1
            if abs(zi) < z_salida or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto