import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_pos": (0.05, 0.45, "float"),
    "ventana_actividad": (5, 50, "int"),
    "umbral_actividad": (0.5, 1.5, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, umbral_pos, ventana_actividad, umbral_actividad, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = high - low
    rango_seguro = rango.where(rango > 0, np.nan)

    pos = (close - low) / rango_seguro
    pos = pos.fillna(0.5)

    ret = close / open_ - 1.0

    vol_media_prev = volume.shift(1).rolling(
        window=int(ventana_actividad), min_periods=int(ventana_actividad)
    ).mean()
    act = volume / vol_media_prev.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "pos": pos,
            "ret": ret,
            "act": act,
            "rango": rango,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_pos, ventana_actividad, umbral_actividad, hold_bars):
    ind = indicators(df, umbral_pos, ventana_actividad, umbral_actividad, hold_bars)

    pos = ind["pos"]
    ret = ind["ret"]
    act = ind["act"]

    cond_entrada = (pos < umbral_pos) & (ret < 0) & (act < umbral_actividad)
    cond_entrada = cond_entrada.fillna(False)

    cond_salida_pos = pos > (1.0 - umbral_pos)
    cond_salida_pos = cond_salida_pos.fillna(False)

    n = len(df)
    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    cond_entrada_arr = cond_entrada.to_numpy(copy=True)
    cond_salida_pos_arr = cond_salida_pos.to_numpy(copy=True)

    hold = int(hold_bars)
    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if cond_salida_pos_arr[i] or barras_en_posicion >= hold:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_entrada_arr[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=df.index, dtype=bool)
    salidas = pd.Series(salidas_arr, index=df.index, dtype=bool)

    return entradas, salidas