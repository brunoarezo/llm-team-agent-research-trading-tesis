import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (15, 100, "int"),
    "mult_tics": (1.5, 5.0, "float"),
    "mult_rango": (1.0, 3.5, "float"),
    "objetivo_atr": (0.2, 1.2, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, ventana, mult_tics, mult_rango, objetivo_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Mediana de volumen de tics (proxy: volumen) de las ventana barras previas
    vol_mediana_prev = volume.shift(1).rolling(ventana, min_periods=ventana).median()
    ratio_vol = volume / vol_mediana_prev

    # Minimo de las ventana barras previas (sin incluir la actual)
    min_prev = low.shift(1).rolling(ventana, min_periods=ventana).min()

    # ATR de ventana barras, calculado con datos hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(ventana, min_periods=ventana).mean()

    rango = high - low
    ratio_rango = rango / atr

    # Posicion del cierre dentro del rango de la barra (0 = low, 1 = high)
    pos_cierre = (close - low) / rango.replace(0, np.nan)

    # Punto medio del rango de la barra de señal + objetivo en unidades de ATR
    midpoint = (high + low) / 2.0
    objetivo_salida = midpoint + objetivo_atr * atr

    out = pd.DataFrame({
        "ratio_vol": ratio_vol,
        "min_prev": min_prev,
        "atr": atr,
        "ratio_rango": ratio_rango,
        "pos_cierre": pos_cierre,
        "objetivo_salida": objetivo_salida,
        "midpoint": midpoint,
    }, index=df.index)

    return out


def generate_signals(df, ventana, mult_tics, mult_rango, objetivo_atr, hold_bars):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ventana, mult_tics, mult_rango, objetivo_atr, hold_bars)

    cond_tics = ind["ratio_vol"] > mult_tics
    cond_barrido = low < ind["min_prev"]
    cond_rango = ind["ratio_rango"] > mult_rango
    cond_absorcion = ind["pos_cierre"] > 0.5

    señal = cond_tics & cond_barrido & cond_rango & cond_absorcion
    señal = señal.fillna(False)

    entries = señal.copy()
    exits = pd.Series(False, index=df.index)

    n = len(df)
    objetivo_arr = ind["objetivo_salida"].to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0
    objetivo_actual = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if close_arr[i] > objetivo_actual or barras_en_pos >= hold_bars:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0

        if (not en_posicion) and entries_arr[i] and not np.isnan(objetivo_arr[i]):
            en_posicion = True
            barras_en_pos = 0
            objetivo_actual = objetivo_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    # Las entradas solo son validas donde el objetivo esta definido (NaNs iniciales)
    entries = entries & ~ind["objetivo_salida"].isna()

    return entries, exits