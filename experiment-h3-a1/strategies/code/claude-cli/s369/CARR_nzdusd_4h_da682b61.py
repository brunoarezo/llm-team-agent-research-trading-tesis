import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (20, 100, "int"),
    "ventana_canal": (10, 60, "int"),
    "retro_atr": (0.3, 2.0, "float"),
    "atr_periodo": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ventana_media, ventana_canal, retro_atr, atr_periodo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    media_larga = close.rolling(ventana_media, min_periods=ventana_media).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    max_canal_prev = high.shift(1).rolling(ventana_canal, min_periods=ventana_canal).max()

    distancia_al_max = max_canal_prev - close

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["atr"] = atr
    out["max_canal_prev"] = max_canal_prev
    out["distancia_al_max"] = distancia_al_max
    out["umbral_retroceso"] = retro_atr * atr
    return out


def generate_signals(df, ventana_media, ventana_canal, retro_atr, atr_periodo, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_media, ventana_canal, retro_atr, atr_periodo, hold_max)

    media_larga = ind["media_larga"]
    max_canal_prev = ind["max_canal_prev"]
    distancia_al_max = ind["distancia_al_max"]
    umbral_retroceso = ind["umbral_retroceso"]

    deriva_intacta = close > media_larga
    retroceso_contenido = (distancia_al_max >= 0) & (distancia_al_max < umbral_retroceso)
    compra_debilidad = close < close.shift(1)

    entries = deriva_intacta & retroceso_contenido & compra_debilidad
    entries = entries.fillna(False)

    ruptura_canal = close > max_canal_prev
    carry_roto = close < media_larga

    salida_tiempo = pd.Series(False, index=df.index)
    bars_since_entry = np.full(len(df), np.inf)
    entry_positions = np.where(entries.values)[0]
    last_entry = -np.inf
    idx_arr = np.arange(len(df))
    bars_since = np.full(len(df), np.inf)
    entry_idx_iter = iter(entry_positions)
    next_entries_sorted = entry_positions
    pos = -1
    ptr = 0
    for i in range(len(df)):
        if ptr < len(next_entries_sorted) and next_entries_sorted[ptr] == i:
            pos = i
            ptr += 1
        bars_since[i] = (i - pos) if pos >= 0 else np.inf
    salida_tiempo = pd.Series(bars_since >= hold_max, index=df.index)

    exits = ruptura_canal | carry_roto | salida_tiempo
    exits = exits.fillna(False)

    return entries, exits