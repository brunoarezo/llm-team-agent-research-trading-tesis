import pandas as pd
import numpy as np

PARAM_SPACE = {
    "compress_n": (4, 16, "int"),
    "atr_n": (10, 60, "int"),
    "compress_ratio": (0.3, 0.9, "float"),
    "max_hold": (4, 48, "int"),
}


def indicators(df, compress_n, atr_n, compress_ratio, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR y rango reciente medidos SIEMPRE sobre barras ya cerradas (shift(1))
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_ref = atr.shift(1)
    recent_range = true_range.shift(1).rolling(compress_n, min_periods=compress_n).mean()
    range_ratio = recent_range / atr_ref

    # Franja horaria asiática (Tokio, aprox. 00:00-09:00). 9h = 18 barras de 30min,
    # holgadamente por encima del máximo de compress_n (16) para que la condición
    # de "todas las barras del lookback dentro de la sesión" pueda cumplirse.
    asian_start_hour = 0
    asian_end_hour = 9
    hour = df.index.hour
    session_mask = pd.Series(
        ((hour >= asian_start_hour) & (hour < asian_end_hour)).astype(float),
        index=df.index,
    )
    # todas las compress_n barras previas (cerradas) deben pertenecer a la sesión asiática
    session_window_ok = session_mask.shift(1).rolling(compress_n, min_periods=compress_n).min()

    # niveles de ruptura/quiebre calculados SOLO con barras previas (nunca la actual)
    prev_high_max = high.shift(1).rolling(compress_n, min_periods=compress_n).max()
    prev_low_min = low.shift(1).rolling(compress_n, min_periods=compress_n).min()

    compression_active = ((range_ratio < compress_ratio) & (session_window_ok >= 1.0)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["recent_range"] = recent_range
    out["range_ratio"] = range_ratio
    out["session_mask"] = session_mask
    out["session_window_ok"] = session_window_ok
    out["prev_high_max"] = prev_high_max
    out["prev_low_min"] = prev_low_min
    out["compression_active"] = compression_active
    return out


def generate_signals(df, compress_n, atr_n, compress_ratio, max_hold):
    ind = indicators(df, compress_n, atr_n, compress_ratio, max_hold)

    compression_active = ind["compression_active"] >= 1.0
    # ruptura: el cierre actual supera el máximo de las compress_n barras PREVIAS
    breakout = df["close"] > ind["prev_high_max"]
    entries = (compression_active & breakout).fillna(False).astype(bool)

    # salida por precio: el cierre cae por debajo del mínimo de las compress_n barras previas
    price_exit = (df["close"] < ind["prev_low_min"]).fillna(False)

    # salida por tiempo: max_hold barras desde la última entrada
    n = len(df)
    bar_pos = np.arange(n)
    entry_pos = np.where(entries.values, bar_pos, np.nan)
    last_entry_pos = pd.Series(entry_pos, index=df.index).ffill()
    bars_since_entry = pd.Series(bar_pos, index=df.index) - last_entry_pos
    time_exit = (bars_since_entry >= max_hold).fillna(False)

    exits = (price_exit | time_exit).fillna(False).astype(bool)

    return entries, exits