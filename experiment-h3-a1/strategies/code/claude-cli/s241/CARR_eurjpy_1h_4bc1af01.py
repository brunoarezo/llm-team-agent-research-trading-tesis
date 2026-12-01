import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 22, "int"),
    "ma_n": (20, 150, "int"),
    "hold_bars": (4, 30, "int"),
}

def indicators(df, hora_entrada, ma_n, hold_bars):
    close = df["close"]
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hora"] = hora
    out["above_sma"] = (close > sma).astype(float)
    return out

def generate_signals(df, hora_entrada, ma_n, hold_bars):
    close = df["close"]
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    hora = df.index.hour

    above_sma = close > sma
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    entries = es_hora_entrada & above_sma

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    below_sma = ~above_sma

    for pos in entry_positions:
        limite_tiempo = pos + hold_bars
        if limite_tiempo < n:
            exits.iloc[limite_tiempo] = True

        inicio_busqueda = pos + 1
        fin_busqueda = min(limite_tiempo, n - 1)
        if inicio_busqueda <= fin_busqueda:
            ventana = below_sma.iloc[inicio_busqueda:fin_busqueda + 1]
            if ventana.any():
                idx_ruptura = ventana.idxmax()
                exits.loc[idx_ruptura] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits