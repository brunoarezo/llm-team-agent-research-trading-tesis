import pandas as pd
import numpy as np

PARAM_SPACE = {
    "a": (5, 20, "int"),
    "b": (30, 100, "int"),
    "r": (0.4, 0.9, "float"),
    "pos_thresh": (0.2, 0.45, "float"),
    "h": (10, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, a, b, r, pos_thresh, h):
    tr = _true_range(df)

    atr_corto = tr.rolling(window=a, min_periods=a).mean()
    atr_largo = tr.rolling(window=b, min_periods=b).mean()

    vol_ratio = atr_corto / atr_largo

    roll_high_a = df["high"].rolling(window=a, min_periods=a).max()
    roll_low_a = df["low"].rolling(window=a, min_periods=a).min()
    range_a = roll_high_a - roll_low_a

    # posición del close dentro del rango de las últimas a barras (0=min, 1=max)
    close_pos = (df["close"] - roll_low_a) / range_a.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["vol_ratio"] = vol_ratio
    out["roll_high_a"] = roll_high_a
    out["roll_low_a"] = roll_low_a
    out["close_pos"] = close_pos
    return out


def generate_signals(df, a, b, r, pos_thresh, h):
    ind = indicators(df, a, b, r, pos_thresh, h)

    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]
    roll_high_a = ind["roll_high_a"]

    compresion = vol_ratio < r
    tercio_inferior = close_pos < pos_thresh

    entries = (compresion & tercio_inferior).fillna(False)

    expansion = vol_ratio > 1.0
    alcanza_max = df["close"] >= roll_high_a

    exits_signal = (expansion | alcanza_max).fillna(False)

    # salida temporal: cierra tras h barras desde la entrada, sin usar
    # información futura, mediante conteo de barras transcurridas desde
    # la última entrada activa
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index)
    last_entry_idx = entry_idx.ffill()
    bars_since_entry = np.arange(len(df)) - last_entry_idx
    time_exit = (bars_since_entry >= h) & last_entry_idx.notna()

    exits = (exits_signal | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits