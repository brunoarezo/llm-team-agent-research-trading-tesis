import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (40, 300, "int"),   # ventana para la media/desv del z-score del spread (media "larga")
    "z_entry": (1.0, 3.0, "float"), # umbral de entrada en desviaciones estandar
    "z_exit": (0.1, 1.0, "float"),  # umbral de salida por reversion a la media
    "vol_n": (5, 60, "int"),        # ventana de volatilidad realizada del spread (firma de desapalancamiento)
    "hold_max": (20, 300, "int"),   # maximo de barras en posicion antes de salir por tiempo
}


def _spread_index(df_a, df_b):
    # Indice comun a ambas patas, ordenado, sin duplicados: evita descuadres de longitud
    idx = df_a.index.intersection(df_b.index)
    idx = idx[~idx.duplicated()]
    return idx.sort_values()


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_n, hold_max):
    idx = _spread_index(df_a, df_b)

    a_close = df_a["close"].reindex(idx)
    b_close = df_b["close"].reindex(idx)

    spread = np.log(a_close) - np.log(b_close)

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()
    z = (spread - media) / desv

    # Volatilidad realizada del spread: firma de desapalancamiento forzado
    spread_ret = spread.diff()
    vol_real = spread_ret.rolling(window=vol_n, min_periods=vol_n).std()
    vol_mediana = vol_real.rolling(window=lookback, min_periods=lookback).median()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_real": vol_real,
            "vol_mediana": vol_mediana,
        },
        index=idx,
    )

    # Se ancla el resultado al indice de la pata A: garantiza longitud == numero de barras
    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_n, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, vol_n, hold_max)

    z = ind["z"].values
    vol_real = ind["vol_real"].values
    vol_mediana = ind["vol_mediana"].values

    n = len(z)
    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        vi = vol_real[i]
        mi = vol_mediana[i]

        if np.isnan(zi) or np.isnan(vi) or np.isnan(mi):
            continue

        vol_alta = vi > mi

        if position == 0:
            if zi <= -z_entry and vol_alta:
                long_entry[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_entry and vol_alta:
                short_entry[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            invalida = zi <= -2.0 * z_entry
            revertido = abs(zi) <= z_exit
            if revertido or bars_in_pos >= hold_max or invalida:
                long_exit[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            invalida = zi >= 2.0 * z_entry
            revertido = abs(zi) <= z_exit
            if revertido or bars_in_pos >= hold_max or invalida:
                short_exit[i] = True
                position = 0
                bars_in_pos = 0

    idx = df_a.index
    entradas_largo = pd.Series(long_entry, index=idx)
    salidas_largo = pd.Series(long_exit, index=idx)
    entradas_corto = pd.Series(short_entry, index=idx)
    salidas_corto = pd.Series(short_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto