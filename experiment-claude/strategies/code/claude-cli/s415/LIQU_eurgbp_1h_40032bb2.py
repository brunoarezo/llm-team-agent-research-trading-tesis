import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dias_norm": (15, 80, "int"),
    "ratio_tics": (0.3, 0.8, "float"),
    "k_sigma": (0.5, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, dias_norm, ratio_tics, k_sigma, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    hour = df.index.hour

    # Mediana rodante del volumen por hora-del-dia, usando solo observaciones
    # pasadas de esa misma hora (desplazada una barra para no usar la actual).
    vol_shift = volume.shift(1)
    hour_median = pd.Series(index=df.index, dtype=float)

    vol_df = pd.DataFrame({"vol": vol_shift, "hour": hour}, index=df.index)
    for h in range(24):
        hmask = vol_df["hour"] == h
        serie_h = vol_df.loc[hmask, "vol"]
        mediana_h = serie_h.rolling(window=dias_norm, min_periods=dias_norm).median()
        hour_median.loc[hmask] = mediana_h

    # Retorno cierre a cierre de la barra recien cerrada
    ret = close.pct_change()

    # Desviacion estandar de los retornos de las ultimas 100 barras (sin la actual)
    ret_std = ret.shift(1).rolling(window=100, min_periods=100).std()

    # Rango de la barra y posicion del cierre dentro del rango
    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango

    # Ratio de volumen de la barra respecto a su mediana horaria
    vol_ratio = volume / hour_median

    # Magnitud del retorno en unidades de desviaciones estandar
    ret_sigma = ret.abs() / ret_std

    punto_medio = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["hour_median_vol"] = hour_median
    out["vol_ratio"] = vol_ratio
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_sigma"] = ret_sigma
    out["pos_cierre"] = pos_cierre
    out["punto_medio"] = punto_medio
    return out


def generate_signals(df, dias_norm, ratio_tics, k_sigma, hold_bars):
    ind = indicators(df, dias_norm, ratio_tics, k_sigma, hold_bars)
    close = df["close"]

    cond_vol = ind["vol_ratio"] < ratio_tics
    cond_ret = (ind["ret"] < 0) & (ind["ret_sigma"] > k_sigma)
    cond_pos = ind["pos_cierre"] < (1.0 / 3.0)

    entries_raw = (cond_vol & cond_ret & cond_pos).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    punto_medio_entrada = np.nan

    entries_arr = entries_raw.values
    close_arr = close.values
    punto_medio_arr = ind["punto_medio"].values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0
                punto_medio_entrada = punto_medio_arr[i]
                entries_out[i] = True
        else:
            bars_in_pos += 1
            salir = False
            if not np.isnan(punto_medio_entrada) and close_arr[i] >= punto_medio_entrada:
                salir = True
            elif bars_in_pos >= hold_bars:
                salir = True

            if salir:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
                punto_medio_entrada = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits