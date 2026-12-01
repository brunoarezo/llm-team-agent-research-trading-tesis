import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (10, 80, "int"),
    "umbral_exp": (1.2, 3.5, "float"),
    "umbral_pos": (0.1, 0.5, "float"),
    "ventana_ma": (10, 100, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, ventana_atr, umbral_exp, umbral_pos, ventana_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = high - low

    norma = tr.shift(1).rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    expansion = tr / norma.replace(0.0, np.nan)

    rango = (high - low).replace(0.0, np.nan)
    pos_cierre = (close - low) / rango

    ma = close.shift(1).rolling(window=ventana_ma, min_periods=ventana_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["norma_tr"] = norma
    out["expansion"] = expansion
    out["pos_cierre"] = pos_cierre
    out["ma"] = ma
    out["close"] = close

    return out


def generate_signals(df, ventana_atr, umbral_exp, umbral_pos, ventana_ma, hold_max):
    ind = indicators(df, ventana_atr, umbral_exp, umbral_pos, ventana_ma, hold_max)

    close = df["close"]

    cond_expansion = ind["expansion"] > umbral_exp
    cond_pos = ind["pos_cierre"] < umbral_pos
    cond_bajo_ma = close < ind["ma"]

    señal_entrada = cond_expansion & cond_pos & cond_bajo_ma
    señal_entrada = señal_entrada.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1

    señal_arr = señal_entrada.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ind["ma"].to_numpy()

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if señal_arr[i]:
                entradas_arr[i] = True
                en_posicion = True
                barra_entrada = i
        else:
            ma_actual = ma_arr[i]
            reversion_completa = (not np.isnan(ma_actual)) and (close_arr[i] > ma_actual)
            tiempo_agotado = (i - barra_entrada) >= hold_max

            if reversion_completa or tiempo_agotado:
                salidas_arr[i] = True
                en_posicion = False
                barra_entrada = -1

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas