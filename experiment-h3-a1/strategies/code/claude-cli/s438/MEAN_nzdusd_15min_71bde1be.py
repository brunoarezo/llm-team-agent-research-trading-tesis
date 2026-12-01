import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hour_start": (18, 23, "int"),
    "window_hours": (1, 5, "int"),
    "span_bars": (3, 16, "int"),
    "drop_atr_mult": (0.5, 2.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def _atr(df, length):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def indicators(df, hour_start, window_hours, span_bars, drop_atr_mult, hold_bars):
    atr = _atr(df, 50)
    close_prev_span = df["close"].shift(span_bars)
    drop = close_prev_span - df["close"]
    drop_threshold = drop_atr_mult * atr
    bullish_bar = df["close"] > df["open"]

    hour = df.index.hour
    hour_end = (hour_start + window_hours) % 24
    if hour_start < hour_end:
        in_window = (hour >= hour_start) & (hour < hour_end)
    else:
        in_window = (hour >= hour_start) | (hour < hour_end)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_prev_span"] = close_prev_span
    out["drop"] = drop
    out["drop_threshold"] = drop_threshold
    out["bullish_bar"] = bullish_bar.astype(float)
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, hour_start, window_hours, span_bars, drop_atr_mult, hold_bars):
    ind = indicators(df, hour_start, window_hours, span_bars, drop_atr_mult, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_window = ind["in_window"].astype(bool).to_numpy()
    drop = ind["drop"].to_numpy()
    drop_threshold = ind["drop_threshold"].to_numpy()
    bullish = ind["bullish_bar"].astype(bool).to_numpy()
    close_prev_span = ind["close_prev_span"].to_numpy()
    close = df["close"].to_numpy()

    valid_signal = (
        in_window
        & ~np.isnan(drop_threshold)
        & ~np.isnan(drop)
        & (drop > drop_threshold)
        & bullish
    )

    # Identificar bloques contiguos de ventana diaria para permitir solo una entrada por ventana.
    window_id = np.zeros(n, dtype=np.int64)
    current_id = 0
    for i in range(n):
        if in_window[i]:
            if i == 0 or not in_window[i - 1]:
                current_id += 1
            window_id[i] = current_id
        else:
            window_id[i] = 0

    taken_windows = set()
    i = 0
    while i < n:
        if valid_signal[i] and window_id[i] != 0 and window_id[i] not in taken_windows:
            entries.iloc[i] = True
            taken_windows.add(window_id[i])

            wid = window_id[i]
            target_level = close_prev_span[i]

            # Fin de ventana ampliada: última barra contigua con el mismo window_id.
            j_end = i
            while j_end + 1 < n and window_id[j_end + 1] == wid:
                j_end += 1

            exit_idx = None
            max_hold_idx = min(i + hold_bars, n - 1)
            for j in range(i + 1, max_hold_idx + 1):
                if j > j_end:
                    break
                if not np.isnan(target_level) and close[j] >= target_level:
                    exit_idx = j
                    break
            if exit_idx is None:
                exit_idx = min(max_hold_idx, j_end)

            exits.iloc[exit_idx] = True
            i = exit_idx + 1
        else:
            i += 1

    return entries, exits