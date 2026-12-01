import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_rapida": (3, 20, "int"),
    "vent_lenta": (30, 150, "int"),
    "ratio_exp": (1.2, 3.0, "float"),
    "hold_bars": (2, 25, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, vent_rapida, vent_lenta, ratio_exp, hold_bars):
    tr = _true_range(df)

    atr_rapido = tr.rolling(vent_rapida, min_periods=vent_rapida).mean()
    atr_lento = tr.rolling(vent_lenta, min_periods=vent_lenta).mean()

    ratio = atr_rapido / atr_lento

    media_rapida_close = df["close"].rolling(vent_rapida, min_periods=vent_rapida).mean()

    # Todo desplazado una barra para evitar look-ahead.
    ratio_prev = ratio.shift(1)
    close_prev = df["close"].shift(1)
    media_rapida_close_prev = media_rapida_close.shift(1)

    expansion_bajista = (close_prev < media_rapida_close_prev).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr_rapido"] = atr_rapido
    out["atr_lento"] = atr_lento
    out["ratio_atr"] = ratio
    out["ratio_atr_prev"] = ratio_prev
    out["media_rapida_close_prev"] = media_rapida_close_prev
    out["close_prev"] = close_prev
    out["expansion_bajista"] = expansion_bajista

    return out


def generate_signals(df, vent_rapida, vent_lenta, ratio_exp, hold_bars):
    ind = indicators(df, vent_rapida, vent_lenta, ratio_exp, hold_bars)

    ratio_prev = ind["ratio_atr_prev"]
    expansion_bajista = ind["expansion_bajista"] > 0.5

    entries = (ratio_prev > ratio_exp) & expansion_bajista
    entries = entries.fillna(False)

    ratio_actual = ind["ratio_atr"]
    salida_normalizacion = (ratio_actual < 1.0).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    normaliza_arr = salida_normalizacion.to_numpy()

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        ventana = normaliza_arr[i + 1: limite + 1]
        pos_rel = np.flatnonzero(ventana)
        if pos_rel.size > 0:
            idx_salida = i + 1 + pos_rel[0]
        else:
            idx_salida = limite
        exits.iloc[idx_salida] = True

    return entries, exits