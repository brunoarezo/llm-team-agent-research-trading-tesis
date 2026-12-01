import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "window_start": (18, 23, "int"),   # hora UTC de inicio de la ventana de relevo (cierre NY -> apertura Tokio)
    "window_len": (1, 4, "int"),       # duración de la ventana en horas
    "ext_len": (2, 10, "int"),         # barras hacia atrás para medir la sobreextensión
    "ext_k": (0.3, 2.5, "float"),      # umbral de sobreextensión en múltiplos de ATR
    "hold_bars": (2, 12, "int"),       # barras máximas en posición
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, window_start, window_len, ext_len, ext_k, hold_bars):
    close = df["close"]
    volume = df["volume"]

    atr = _atr(df, 14)

    ret_cum = close - close.shift(ext_len)
    ext_atr = ret_cum / atr.replace(0.0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)

    window_end = (window_start + window_len) % 24
    if window_end > window_start:
        in_window = (hour >= window_start) & (hour < window_end)
    else:
        in_window = (hour >= window_start) | (hour < window_end)

    # mediana histórica (causal) del volumen a esa misma hora del día,
    # usando solo observaciones estrictamente anteriores a la barra actual
    vol_median_same_hour = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(100, min_periods=10).median()
    )
    thin_book = volume < vol_median_same_hour

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_cum": ret_cum,
            "ext_atr": ext_atr,
            "hour": hour,
            "in_window": in_window,
            "vol_median_same_hour": vol_median_same_hour,
            "thin_book": thin_book,
        },
        index=df.index,
    )
    return out


def generate_signals(df, window_start, window_len, ext_len, ext_k, hold_bars):
    ind = indicators(df, window_start, window_len, ext_len, ext_k, hold_bars)

    overextended = ind["ext_atr"] <= -ext_k
    raw_signal = (ind["in_window"] & overextended & ind["thin_book"]).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    target_level = np.inf

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            price_recovered = close[i] >= target_level
            time_expired = bars_in_pos >= hold_bars
            if price_recovered or time_expired:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                target_level = np.inf
        else:
            if raw_signal[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                start_idx = i - ext_len
                target_level = close[start_idx] if start_idx >= 0 else np.inf

    return entries, exits