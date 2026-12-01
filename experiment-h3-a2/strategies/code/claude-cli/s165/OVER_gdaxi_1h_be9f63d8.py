import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 19, "int"),
    "hora_apertura": (8, 12, "int"),
    "n_tendencia": (100, 300, "int"),
    "hold_max": (12, 48, "int"),
}


def indicators(df, hora_cierre, hora_apertura, n_tendencia, hold_max):
    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["hora"] = hora
    out["close_sobre_sma"] = df["close"] - sma_tendencia
    return out


def generate_signals(df, hora_cierre, hora_apertura, n_tendencia, hold_max):
    close = df["close"]
    n = len(df)
    hora = pd.Series(df.index.hour, index=df.index)

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    es_hora_cierre = (hora == hora_cierre)
    es_hora_apertura = (hora == hora_apertura)
    filtro_tendencia = close > sma_tendencia

    entries = (es_hora_cierre & filtro_tendencia).to_numpy()
    exits = np.zeros(n, dtype=bool)

    idx_entradas = np.flatnonzero(entries)
    es_hora_apertura_arr = es_hora_apertura.to_numpy()

    for i in idx_entradas:
        limite = min(i + hold_max, n - 1)
        salida_encontrada = False
        for j in range(i + 1, limite + 1):
            if es_hora_apertura_arr[j]:
                exits[j] = True
                salida_encontrada = True
                break
        if not salida_encontrada:
            exits[limite] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits