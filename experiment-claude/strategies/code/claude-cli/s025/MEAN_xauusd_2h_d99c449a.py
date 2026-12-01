import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),
    "caida_min": (0.5, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "n_media": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_seq, caida_min, n_atr, n_media, hold_max):
    close = df["close"]

    down = (close < close.shift(1)).astype(int)
    # contador de cierres consecutivos a la baja, reinicia en cada subida
    grp = (down == 0).cumsum()
    racha_bajista = down.groupby(grp).cumsum()

    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    media_corta = close.rolling(n_media, min_periods=n_media).mean()

    # cierre de referencia previo al inicio de la racha actual:
    # close.shift(racha_bajista) tomado fila a fila
    ref_close = pd.Series(np.nan, index=df.index)
    close_vals = close.values
    racha_vals = racha_bajista.values
    for i in range(len(df)):
        r = racha_vals[i]
        if r > 0 and i - r >= 0:
            ref_close.iloc[i] = close_vals[i - r]

    caida_acumulada = ref_close - close
    caida_en_atr = caida_acumulada / atr

    out = pd.DataFrame(index=df.index)
    out["racha_bajista"] = racha_bajista
    out["atr"] = atr
    out["media_corta"] = media_corta
    out["ref_close"] = ref_close
    out["caida_acumulada"] = caida_acumulada
    out["caida_en_atr"] = caida_en_atr
    return out


def generate_signals(df, n_seq, caida_min, n_atr, n_media, hold_max):
    ind = indicators(df, n_seq, caida_min, n_atr, n_media, hold_max)
    close = df["close"]
    high = df["high"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    racha = ind["racha_bajista"]
    caida_en_atr = ind["caida_en_atr"]
    media_corta = ind["media_corta"]

    señal_entrada = (racha >= n_seq) & (caida_en_atr >= caida_min)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    for i in range(n):
        if not in_position:
            if señal_entrada.iloc[i] and not np.isnan(media_corta.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high.iloc[i]
        else:
            bars_held = i - entry_idx
            cond_media = (not np.isnan(media_corta.iloc[i])) and (close.iloc[i] > media_corta.iloc[i])
            cond_max = close.iloc[i] > entry_high
            cond_hold = bars_held >= hold_max
            if cond_media or cond_max or cond_hold:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan

    return entries, exits