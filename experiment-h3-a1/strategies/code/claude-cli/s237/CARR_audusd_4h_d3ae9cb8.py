import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 120, "int"),
    "n_pendiente": (5, 40, "int"),
    "hold_bars": (3, 15, "int"),
}


def indicators(df, n_tendencia, n_pendiente, hold_bars):
    close = df["close"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    sma_pasada = sma_tendencia.shift(n_pendiente)
    pendiente = sma_tendencia - sma_pasada

    # Marca de barra de reapertura semanal: primer índice de cada semana ISO.
    semana_id = pd.Index(df.index).to_series(index=df.index).dt.to_period("W")
    es_reapertura = semana_id.ne(semana_id.shift(1))

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["pendiente"] = pendiente
    out["es_reapertura"] = es_reapertura.astype(bool)
    out["por_encima_sma"] = close > sma_tendencia
    out["tendencia_ascendente"] = pendiente > 0
    return out


def generate_signals(df, n_tendencia, n_pendiente, hold_bars):
    ind = indicators(df, n_tendencia, n_pendiente, hold_bars)
    close = df["close"]
    n = len(df)

    condicion_carry = ind["por_encima_sma"] & ind["tendencia_ascendente"] & ind["sma_tendencia"].notna() & ind["pendiente"].notna()
    disparo_entrada = ind["es_reapertura"] & condicion_carry

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    en_posicion = False
    barras_en_pos = 0

    entradas_arr = disparo_entrada.to_numpy()
    por_encima_arr = ind["por_encima_sma"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            corte_estructura = not por_encima_arr[i]
            tiempo_cumplido = barras_en_pos >= hold_bars
            if corte_estructura or tiempo_cumplido:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if entradas_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_pos = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits