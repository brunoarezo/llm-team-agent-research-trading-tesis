import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (80, 250, "int"),
    "ma_corta": (10, 40, "int"),
    "n_pendiente": (10, 40, "int"),
    "k_atr": (0.1, 1.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_larga, ma_corta, n_pendiente, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(ma_larga).mean()
    sma_corta = close.rolling(ma_corta).mean()
    sma_larga_prev = sma_larga.shift(n_pendiente)
    pendiente = sma_larga - sma_larga_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    min_n_pendiente = low.rolling(n_pendiente).min()

    banda_salida = sma_corta + k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["pendiente"] = pendiente
    out["atr"] = atr
    out["min_n_pendiente"] = min_n_pendiente
    out["banda_salida"] = banda_salida
    return out


def generate_signals(df, ma_larga, ma_corta, n_pendiente, k_atr, hold_max):
    close = df["close"]
    ind = indicators(df, ma_larga, ma_corta, n_pendiente, k_atr, hold_max)

    sma_larga = ind["sma_larga"]
    sma_corta = ind["sma_corta"]
    pendiente = ind["pendiente"]
    min_n_pendiente = ind["min_n_pendiente"]
    banda_salida = ind["banda_salida"]

    tendencia_larga_activa = (close > sma_larga) & (pendiente > 0)

    close_prev = close.shift(1)
    sma_corta_prev = sma_corta.shift(1)
    cruce_bajista = (close_prev >= sma_corta_prev) & (close < sma_corta)
    debajo_media_corta = close < sma_corta
    retroceso = cruce_bajista | debajo_media_corta

    no_ruptura_bajista = close > min_n_pendiente

    entries_raw = tendencia_larga_activa & retroceso & no_ruptura_bajista
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    valid = (
        sma_larga.notna()
        & sma_corta.notna()
        & pendiente.notna()
        & min_n_pendiente.notna()
        & banda_salida.notna()
    )

    close_vals = close.values
    sma_larga_vals = sma_larga.values
    banda_salida_vals = banda_salida.values
    entries_raw_vals = entries_raw.values
    valid_vals = valid.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if not en_posicion:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_ganadora = close_vals[i] > banda_salida_vals[i]
            invalidacion = close_vals[i] < sma_larga_vals[i]
            tiempo_agotado = barras_en_posicion >= hold_max

            if salida_ganadora or invalidacion or tiempo_agotado:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits