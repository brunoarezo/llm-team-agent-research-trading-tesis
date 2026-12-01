import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 300, "int"),
    "n_corto": (10, 50, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "n_atr": (7, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_largo, n_corto, k_atr, n_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_largo = close.rolling(n_largo).mean()
    ma_corto = close.rolling(n_corto).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    banda_inferior = ma_corto - k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ma_largo"] = ma_largo
    out["ma_corto"] = ma_corto
    out["atr"] = atr
    out["banda_inferior"] = banda_inferior
    out["regimen_alcista"] = (close > ma_largo).astype(float)
    return out


def generate_signals(df, n_largo, n_corto, k_atr, n_atr, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n_largo, n_corto, k_atr, n_atr, hold_max)
    ma_largo = ind["ma_largo"]
    ma_corto = ind["ma_corto"]
    banda_inferior = ind["banda_inferior"]

    regimen_alcista = close > ma_largo
    retroceso_profundo = close < banda_inferior
    vela_alcista = close > open_

    valido = ma_largo.notna() & ma_corto.notna() & banda_inferior.notna()

    entradas = regimen_alcista & retroceso_profundo & vela_alcista & valido
    entradas = entradas.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_vals = entradas.values
    close_vals = close.values
    ma_corto_vals = ma_corto.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir_por_media = (not np.isnan(ma_corto_vals[i])) and close_vals[i] > ma_corto_vals[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entradas_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entradas, exits