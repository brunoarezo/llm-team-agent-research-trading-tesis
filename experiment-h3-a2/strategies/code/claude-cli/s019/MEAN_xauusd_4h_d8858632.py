import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (5, 20, "int"),
    "n_atr": (10, 40, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "n_salida": (3, 20, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_ret, n_atr, k_entrada, n_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_1 = close.pct_change()
    ret_acum = close.pct_change(n_ret)
    std_ret = ret_1.rolling(n_atr).std()

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    sma_salida = close.rolling(n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["std_ret"] = std_ret
    out["umbral_entrada"] = -k_entrada * std_ret
    out["pos_en_rango"] = pos_en_rango
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, n_ret, n_atr, k_entrada, n_salida, hold_max):
    close = df["close"]

    ind = indicators(df, n_ret, n_atr, k_entrada, n_salida, hold_max)

    ret_acum_prev = ind["ret_acum"].shift(1)
    umbral_prev = ind["umbral_entrada"].shift(1)
    pos_en_rango_prev = ind["pos_en_rango"].shift(1)
    sma_salida_prev = ind["sma_salida"].shift(1)
    close_prev = close.shift(1)

    entradas = (ret_acum_prev < umbral_prev) & (pos_en_rango_prev < (1.0 / 3.0))
    entradas = entradas.fillna(False)

    salida_media = close_prev > sma_salida_prev
    salida_media = salida_media.fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)
    entradas_arr = entradas.to_numpy()
    salida_media_arr = salida_media.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_media_arr[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    salidas = pd.Series(exits, index=df.index)

    return entradas, salidas