import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (5, 30, "int"),
    "vol_k": (1.0, 3.0, "float"),
    "ma_salida": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, comp_n, vol_k, ma_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    # rango medio de las comp_n barras cerradas anteriores a la barra actual
    compress_mean = rng.rolling(comp_n).mean().shift(1)
    # umbral: decil inferior de los últimos 250 valores de ese estadístico
    compress_threshold = compress_mean.rolling(250, min_periods=50).quantile(0.10)

    # máximo de las comp_n barras previas (sin incluir la actual)
    prev_high = high.rolling(comp_n).max().shift(1)

    vol_ma20 = volume.rolling(20).mean()
    volume_ratio = volume / vol_ma20

    exit_ma = close.rolling(ma_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["compress_mean"] = compress_mean
    out["compress_threshold"] = compress_threshold
    out["prev_high"] = prev_high
    out["volume_ratio"] = volume_ratio
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, comp_n, vol_k, ma_salida, hold_max):
    ind = indicators(df, comp_n, vol_k, ma_salida, hold_max)

    close = df["close"]
    volume = df["volume"]

    compression = ind["compress_mean"] <= ind["compress_threshold"]
    breakout = close > ind["prev_high"]
    vol_ma20 = volume.rolling(20).mean()
    volume_ok = volume > (vol_k * vol_ma20)

    entries = (compression & breakout & volume_ok).fillna(False)

    # salida por media móvil
    ma_exit = (close < ind["exit_ma"]).fillna(False)

    # salida por tiempo máximo en posición (hold_max barras desde la última entrada)
    idx_arr = np.arange(len(df), dtype=float)
    entry_idx_raw = np.where(entries.values, idx_arr, np.nan)
    entry_idx_series = pd.Series(entry_idx_raw, index=df.index).ffill()
    bars_since_entry = idx_arr - entry_idx_series.values
    have_entry = ~entry_idx_series.isna().values
    hold_exit = pd.Series(
        have_entry & (bars_since_entry >= hold_max), index=df.index
    )

    exits = (ma_exit | hold_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits