import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_tokio": (0, 4, "int"),
    "ma_largo": (50, 300, "int"),
    "barras_prev": (3, 20, "int"),
    "hold_barras": (4, 16, "int"),
}


def indicators(df, hora_tokio, ma_largo, barras_prev, hold_barras):
    close = df["close"]
    low = df["low"]

    sma_largo = close.rolling(ma_largo).mean()
    ret_prev = close.pct_change(barras_prev)
    min_prev = low.rolling(barras_prev).min()

    hora = df.index.hour
    dia_semana = df.index.dayofweek

    es_hora_tokio = (hora == hora_tokio)
    es_dia_habil = dia_semana < 5

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["ret_prev"] = ret_prev
    out["min_prev"] = min_prev
    out["es_hora_tokio"] = es_hora_tokio.astype(int)
    out["es_dia_habil"] = es_dia_habil.astype(int)
    out["por_encima_sma"] = (close > sma_largo).astype(int)
    return out


def generate_signals(df, hora_tokio, ma_largo, barras_prev, hold_barras):
    close = df["close"]
    low = df["low"]

    sma_largo = close.rolling(ma_largo).mean()
    ret_prev = close.pct_change(barras_prev)
    min_prev = low.rolling(barras_prev).min()

    hora = df.index.hour
    dia_semana = df.index.dayofweek

    es_hora_tokio = pd.Series(hora == hora_tokio, index=df.index)
    es_dia_habil = pd.Series(dia_semana < 5, index=df.index)

    filtro_tendencia = close > sma_largo
    filtro_cesion = ret_prev < 0

    entries = es_hora_tokio & es_dia_habil & filtro_tendencia & filtro_cesion
    entries = entries.fillna(False)

    # Salida temporal: tras hold_barras barras desde cada entrada
    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = np.zeros(n, dtype=bool)

    stop_level = pd.Series(np.nan, index=df.index)

    for idx in entry_idx:
        salida_tiempo = idx + hold_barras
        if salida_tiempo < n:
            exits[salida_tiempo] = True

        nivel_stop = min_prev.iloc[idx]
        fin = min(idx + hold_barras + 1, n)
        if not np.isnan(nivel_stop):
            for j in range(idx + 1, fin):
                if low.iloc[j] < nivel_stop:
                    exits[j] = True
                    break

    exits = pd.Series(exits, index=df.index)

    return entries, exits