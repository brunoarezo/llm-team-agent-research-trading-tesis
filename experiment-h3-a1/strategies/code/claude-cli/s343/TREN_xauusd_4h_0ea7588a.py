import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (30, 100, "int"),
    "n_pendiente": (3, 20, "int"),
    "n_corta": (20, 70, "int"),
    "hold_bars": (6, 20, "int"),
    "max_amplitud": (0.0005, 0.02, "float"),
}


def indicators(df, n_larga, n_pendiente, n_corta, hold_bars, max_amplitud):
    close = df["close"]
    low = df["low"]

    sma_larga = close.rolling(n_larga).mean()
    sma_larga_prev = sma_larga.shift(n_pendiente)
    sma_corta = close.rolling(n_corta).mean()

    pendiente_larga = sma_larga - sma_larga_prev
    tendencia_valida = (close > sma_larga) & (pendiente_larga > 0)

    retroceso_efectivo = low < sma_corta
    cierre_sobre_corta = close > sma_corta

    amplitud_bajo_corta = (sma_corta - low) / sma_corta

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_larga_prev"] = sma_larga_prev
    out["pendiente_larga"] = pendiente_larga
    out["sma_corta"] = sma_corta
    out["tendencia_valida"] = tendencia_valida.astype(float)
    out["retroceso_efectivo"] = retroceso_efectivo.astype(float)
    out["cierre_sobre_corta"] = cierre_sobre_corta.astype(float)
    out["amplitud_bajo_corta"] = amplitud_bajo_corta
    return out


def generate_signals(df, n_larga, n_pendiente, n_corta, hold_bars, max_amplitud):
    close = df["close"]
    low = df["low"]

    sma_larga = close.rolling(n_larga).mean()
    sma_larga_prev = sma_larga.shift(n_pendiente)
    sma_corta = close.rolling(n_corta).mean()

    pendiente_larga = sma_larga - sma_larga_prev
    tendencia_valida = (close > sma_larga) & (pendiente_larga > 0)

    retroceso_efectivo = low < sma_corta
    cierre_sobre_corta = close > sma_corta

    amplitud_bajo_corta = (sma_corta - low) / sma_corta
    amplitud_contenida = amplitud_bajo_corta <= max_amplitud

    valido = (
        tendencia_valida
        & retroceso_efectivo
        & cierre_sobre_corta
        & amplitud_contenida
        & sma_larga.notna()
        & sma_larga_prev.notna()
        & sma_corta.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    valido_arr = valido.to_numpy()
    close_arr = close.to_numpy()
    sma_larga_arr = sma_larga.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            cierre_bajo_larga = (
                not np.isnan(sma_larga_arr[i]) and close_arr[i] < sma_larga_arr[i]
            )
            if barras_en_posicion >= hold_bars or cierre_bajo_larga:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if valido_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits