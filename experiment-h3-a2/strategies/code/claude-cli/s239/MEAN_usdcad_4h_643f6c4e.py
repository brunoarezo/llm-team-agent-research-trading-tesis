import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "umbral_pos": (0.10, 0.45, "float"),
    "m_media": (10, 80, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_rango, umbral_pos, m_media, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_high = high.shift(1).rolling(window=n_rango, min_periods=n_rango).max()
    range_low = low.shift(1).rolling(window=n_rango, min_periods=n_rango).min()
    range_span = (range_high - range_low).replace(0, np.nan)

    pos_relativa = (close - range_low) / range_span

    vol_mediana = volume.shift(1).rolling(window=n_rango, min_periods=n_rango).median()
    vol_actual = volume

    media_movil = close.shift(1).rolling(window=m_media, min_periods=m_media).mean()

    out = pd.DataFrame(index=df.index)
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["pos_relativa"] = pos_relativa
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["media_movil"] = media_movil
    out["close"] = close

    return out


def generate_signals(df, n_rango, umbral_pos, m_media, hold_max):
    ind = indicators(df, n_rango, umbral_pos, m_media, hold_max)

    pos_relativa = ind["pos_relativa"]
    vol_actual = ind["vol_actual"]
    vol_mediana = ind["vol_mediana"]
    media_movil = ind["media_movil"]
    close = ind["close"]

    valid = pos_relativa.notna() & vol_mediana.notna() & media_movil.notna()

    cond_extremo_bajo = pos_relativa < umbral_pos
    cond_baja_participacion = vol_actual < vol_mediana
    cond_bajo_media = close < media_movil

    entries = valid & cond_extremo_bajo & cond_baja_participacion & cond_bajo_media
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    pos_relativa_arr = pos_relativa.to_numpy()
    valid_arr = valid.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            salida_por_reversion = valid_arr[i] and pos_relativa_arr[i] > 0.5
            salida_por_tiempo = bars_in_pos >= hold_max
            if salida_por_reversion or salida_por_tiempo:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits