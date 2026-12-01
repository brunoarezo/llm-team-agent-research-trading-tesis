import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_compresion": (10, 60, "int"),
    "n_canal": (5, 40, "int"),
    "k_vol": (1.0, 3.0, "float"),
    "hold_bars": (5, 50, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, n_compresion, n_canal, k_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(df)
    atr = tr.rolling(n_atr).mean()

    # La compresion se evalua sobre la barra PREVIA a la ruptura, no sobre la
    # barra actual: si exigieramos el minimo de ATR en la misma barra donde
    # ya exigimos expansion de volumen, la propia ruptura ensancha el true
    # range de esa barra y la condicion de "minimo" nunca se cumpliria a la
    # vez que el breakout -> señal que jamas dispara. Por eso se mira
    # atr.shift(1): compresion confirmada con barras ya cerradas antes de t.
    atr_prev = atr.shift(1)
    atr_min_compresion = atr_prev.rolling(n_compresion).min()

    # Canal de ruptura: solo con velas anteriores a t (shift(1) antes del
    # rolling), para no incluir la barra actual en su propio umbral.
    canal_alto = high.shift(1).rolling(n_canal).max()
    canal_bajo = low.shift(1).rolling(n_canal).min()

    vol_mean = volume.shift(1).rolling(n_atr).mean()
    vol_ratio = volume / vol_mean

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["atr_min_compresion"] = atr_min_compresion
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_atr, n_compresion, n_canal, k_vol, hold_bars):
    close = df["close"]
    ind = indicators(df, n_atr, n_compresion, n_canal, k_vol, hold_bars)

    # Compresion confirmada en barras previas (evita la contradiccion con
    # la expansion de tics/volumen que exige la propia barra de entrada).
    is_compressed = ind["atr_prev"] <= (ind["atr_min_compresion"] + 1e-12)
    breakout_price = close > ind["canal_alto"]
    vol_expansion = ind["vol_ratio"] > k_vol

    entries = (is_compressed & breakout_price & vol_expansion).fillna(False)

    # Salida por ruptura del extremo opuesto del canal.
    exit_channel = (close < ind["canal_bajo"]).fillna(False)

    # Salida por tiempo: hold_bars barras despues de la ultima entrada,
    # calculado solo con informacion pasada (forward-fill del indice de la
    # ultima entrada observada hasta t).
    n = len(df)
    idx_array = np.arange(n)
    entry_idx = np.where(entries.values, idx_array, np.nan)
    last_entry_idx = pd.Series(entry_idx, index=df.index).ffill()
    bars_since_entry = idx_array - last_entry_idx.values
    exit_time = pd.Series(
        (bars_since_entry >= hold_bars) & last_entry_idx.notna().values,
        index=df.index,
    )

    exits = (exit_channel | exit_time).fillna(False)

    return entries, exits