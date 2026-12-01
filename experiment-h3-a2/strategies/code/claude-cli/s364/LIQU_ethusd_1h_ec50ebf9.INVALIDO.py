import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (3, 12, "int"),
    "X": (1.0, 6.0, "float"),
    "W": (10, 50, "int"),
    "V": (1.2, 4.0, "float"),
    "n": (0.5, 3.0, "float"),
}


def indicators(df, K, X, W, V, n):
    close = df["close"]
    volume = df["volume"]

    ret_K = close.pct_change(K) * 100.0

    vol_mean_W = volume.rolling(W).mean()
    vol_ratio = volume / vol_mean_W

    ma_W = close.rolling(W).mean()
    std_W = close.rolling(W).std()
    lower_band = ma_W - n * std_W

    prev_close = close.shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_K"] = ret_K
    out["vol_mean_W"] = vol_mean_W
    out["vol_ratio"] = vol_ratio
    out["ma_W"] = ma_W
    out["std_W"] = std_W
    out["lower_band"] = lower_band
    out["atr_14"] = atr_14
    return out


def generate_signals(df, K, X, W, V, n):
    ind = indicators(df, K, X, W, V, n)
    close = df["close"]

    cond_drop = ind["ret_K"] < -X
    cond_vol = ind["vol_ratio"] > V
    cond_band = close < ind["lower_band"]

    entries = (cond_drop & cond_vol & cond_band).fillna(False)

    # Salida por normalizacion de media
    exit_mean = close > ind["ma_W"]

    # Salida por normalizacion de volatilidad: ATR actual por debajo del ATR
    # registrado en la barra de entrada, con close por encima del precio de
    # entrada en esa misma barra de entrada.
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), -1), index=df.index)
    entry_idx = entry_idx.replace(-1, np.nan).ffill()

    atr_vals = ind["atr_14"].to_numpy()
    close_vals = close.to_numpy()
    idx_vals = entry_idx.to_numpy()

    atr_at_entry = np.full(len(df), np.nan)
    close_at_entry = np.full(len(df), np.nan)
    valid = ~np.isnan(idx_vals)
    valid_idx = idx_vals[valid].astype(int)
    atr_at_entry[valid] = atr_vals[valid_idx]
    close_at_entry[valid] = close_vals[valid_idx]

    atr_at_entry_s = pd.Series(atr_at_entry, index=df.index)
    close_at_entry_s = pd.Series(close_at_entry, index=df.index)

    exit_vol_norm = (ind["atr_14"] < atr_at_entry_s) & (close > close_at_entry_s)

    # Salida por tiempo: H barras desde la entrada (H derivado de W, ligado a
    # parametro existente para no anadir un sexto parametro de solo-tamano).
    H = max(int(W), 1)
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx
    exit_time = bars_since_entry >= H

    exits = (exit_mean | exit_vol_norm | exit_time).fillna(False)
    exits = exits & entry_idx.notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits