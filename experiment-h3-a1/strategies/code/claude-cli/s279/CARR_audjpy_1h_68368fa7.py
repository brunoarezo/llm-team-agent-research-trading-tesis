import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (14, 22, "int"),
    "n_horas": (2, 8, "int"),
    "sma_n": (20, 300, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, h_ini, n_horas, sma_n, hold_bars):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    hour = df.index.hour
    h_fin = (h_ini + n_horas) % 24
    if h_ini < h_fin:
        en_ventana = (hour >= h_ini) & (hour < h_fin)
    else:
        en_ventana = (hour >= h_ini) | (hour < h_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    tendencia_ok = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["en_ventana"] = en_ventana.astype(float)
    out["tendencia_ok"] = tendencia_ok.astype(float)
    return out


def generate_signals(df, h_ini, n_horas, sma_n, hold_bars):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    hour = df.index.hour
    h_fin = (h_ini + n_horas) % 24
    if h_ini < h_fin:
        en_ventana = (hour >= h_ini) & (hour < h_fin)
    else:
        en_ventana = (hour >= h_ini) | (hour < h_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    tendencia_ok = close > sma
    candidato = en_ventana & tendencia_ok & sma.notna()

    fecha = pd.Series(df.index.date, index=df.index)
    ya_entro_hoy = fecha.duplicated(keep=False) & candidato
    # queremos solo la primera barra candidata de cada día
    primera_del_dia = candidato & ~(candidato.groupby(fecha).cumsum().shift(1).fillna(0).astype(bool) & candidato.groupby(fecha).cumsum().gt(1))

    # Implementación robusta: marcar la primera ocurrencia True por día
    cum_por_dia = candidato.groupby(fecha).cumsum()
    entradas = candidato & (cum_por_dia == 1)

    entradas = entradas.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entradas.values]
    exit_mask = np.zeros(n, dtype=bool)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exit_mask[exit_pos] = True

    salidas = pd.Series(exit_mask, index=df.index)

    return entradas, salidas