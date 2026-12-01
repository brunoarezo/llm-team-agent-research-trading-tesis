import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_lento": (40, 150, "int"),
    "ma_rapido": (5, 40, "int"),
    "retroceso_atr": (0.1, 1.2, "float"),
    "objetivo_atr": (1.0, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_lento, ma_rapido, retroceso_atr, objetivo_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_lenta = close.rolling(ma_lento).mean()
    ma_rapida = close.rolling(ma_rapido).mean()

    prev_close = close.shift(1)
    rango_verdadero = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = rango_verdadero.rolling(14).mean()

    ma_lenta_pendiente = ma_lenta - ma_lenta.shift(20)
    low_min3 = low.rolling(3).min()
    retroceso_profundidad = (ma_rapida - low_min3) / atr

    out = pd.DataFrame(
        {
            "ma_lenta": ma_lenta,
            "ma_rapida": ma_rapida,
            "atr": atr,
            "ma_lenta_pendiente": ma_lenta_pendiente,
            "low_min3": low_min3,
            "retroceso_profundidad": retroceso_profundidad,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_lento, ma_rapido, retroceso_atr, objetivo_atr, hold_max):
    ind = indicators(df, ma_lento, ma_rapido, retroceso_atr, objetivo_atr, hold_max)
    close = df["close"]

    estructura_alcista = (ind["ma_lenta_pendiente"] > 0) & (close > ind["ma_lenta"])
    cruce_abajo_previo = close.shift(1) < ind["ma_rapida"].shift(1)
    cruce_arriba_actual = close > ind["ma_rapida"]
    retroceso_valido = ind["retroceso_profundidad"] > retroceso_atr

    senal_entrada = (
        estructura_alcista & cruce_abajo_previo & cruce_arriba_actual & retroceso_valido
    ).fillna(False)

    ruptura_estructura = (close < ind["ma_lenta"]).fillna(False)

    n = len(df)
    atr_val = ind["atr"].to_numpy()
    close_val = close.to_numpy()
    senal_arr = senal_entrada.to_numpy()
    ruptura_arr = ruptura_estructura.to_numpy()

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    objetivo_precio = 0.0
    barra_entrada = 0

    for i in range(n):
        if en_posicion:
            salir = False
            if ruptura_arr[i]:
                salir = True
            elif close_val[i] >= objetivo_precio:
                salir = True
            elif (i - barra_entrada) >= hold_max:
                salir = True
            if salir:
                salidas[i] = True
                en_posicion = False
        else:
            if senal_arr[i] and not np.isnan(atr_val[i]):
                entradas[i] = True
                en_posicion = True
                objetivo_precio = close_val[i] + objetivo_atr * atr_val[i]
                barra_entrada = i

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits