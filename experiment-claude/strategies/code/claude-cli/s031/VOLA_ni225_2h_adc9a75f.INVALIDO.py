import pandas as pd
import numpy as np

PARAM_SPACE = {
    "c": (5, 30, "int"),        # barras (2h) para rango corto / ruptura / media
    "s": (0.3, 0.9, "float"),   # umbral de compresión (ATR_c / ATR_5c)
    "v": (1.2, 4.0, "float"),   # múltiplo de volumen sobre la mediana
    "h": (5, 40, "int"),        # barras máximas en posición
}


def indicators(df, c, s, v, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_c = tr.rolling(window=c, min_periods=c).mean()
    atr_5c = tr.rolling(window=5 * c, min_periods=5 * c).mean()
    compression_ratio = atr_c / atr_5c

    # nivel de ruptura y media móvil calculados solo con barras PREVIAS
    breakout_level = close.shift(1).rolling(window=c, min_periods=c).max()
    ma_c = close.rolling(window=c, min_periods=c).mean()

    vol_median_5c = volume.shift(1).rolling(window=5 * c, min_periods=5 * c).median()
    volume_ratio = volume / vol_median_5c

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_c"] = atr_c
    out["atr_5c"] = atr_5c
    out["compression_ratio"] = compression_ratio
    out["breakout_level"] = breakout_level
    out["ma_c"] = ma_c
    out["vol_median_5c"] = vol_median_5c
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, c, s, v, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, c, s, v, h)
    compression_ratio = ind["compression_ratio"]
    breakout_level = ind["breakout_level"]
    ma_c = ind["ma_c"]
    vol_median_5c = ind["vol_median_5c"]

    # la compresión no tiene por qué coincidir con la propia barra de ruptura
    # (el rango se expande justo en esa barra): se "arma" la señal si hubo
    # compresión en cualquiera de las últimas c barras.
    compression_signal = (compression_ratio < s).fillna(False)
    armed = compression_signal.rolling(window=c, min_periods=1).max().astype(bool)

    breakout_bar = (
        armed
        & (close > breakout_level)
        & (volume > v * vol_median_5c)
    ).fillna(False)

    # se entra en la apertura de la barra siguiente a la ruptura
    entries = breakout_bar.shift(1, fill_value=False)

    # mínimo de la barra de ruptura, propagado mientras dura la posición
    entry_low = low.shift(1).where(entries)
    active_stop = entry_low.ffill()

    exit_trend = close < ma_c
    exit_stop = active_stop.notna() & (low < active_stop)
    exit_time = entries.shift(h, fill_value=False)

    exits = (exit_trend | exit_stop | exit_time).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits