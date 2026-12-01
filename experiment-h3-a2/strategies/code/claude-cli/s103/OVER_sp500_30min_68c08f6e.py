import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (15, 17, "int"),
    "hold_bars": (10, 18, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_cierre, hold_bars, atr_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    minuto = pd.Series(df.index.minute, index=df.index)
    es_barra_cierre = (hora == hora_cierre) & (minuto == 0)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["hora"] = hora
    out["minuto"] = minuto
    out["es_barra_cierre"] = es_barra_cierre.astype(float)
    return out


def generate_signals(df, hora_cierre, hold_bars, atr_n, stop_atr):
    close = df["close"]
    ind = indicators(df, hora_cierre, hold_bars, atr_n, stop_atr)
    atr = ind["atr"]
    es_barra_cierre = ind["es_barra_cierre"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(es_barra_cierre.to_numpy())

    en_posicion = False
    idx_entrada = -1
    precio_entrada = np.nan
    atr_entrada = np.nan

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - idx_entrada
            stop_disparado = False
            if not np.isnan(atr_entrada):
                nivel_stop = precio_entrada - stop_atr * atr_entrada
                if close_arr[i] < nivel_stop:
                    stop_disparado = True

            if barras_transcurridas >= hold_bars or stop_disparado:
                exits.iloc[i] = True
                en_posicion = False
                idx_entrada = -1
                precio_entrada = np.nan
                atr_entrada = np.nan

        if (not en_posicion) and (i in entry_set):
            entries.iloc[i] = True
            en_posicion = True
            idx_entrada = i
            precio_entrada = close_arr[i]
            atr_entrada = atr_arr[i]

    if en_posicion and n > 0:
        exits.iloc[n - 1] = True

    entries = entries & (~exits)
    return entries, exits