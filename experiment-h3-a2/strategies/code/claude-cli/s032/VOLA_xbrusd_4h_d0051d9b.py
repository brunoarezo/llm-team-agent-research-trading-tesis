import pandas as pd
import numpy as np

PARAM_SPACE = {
    "C": (10, 40, "int"),
    "p": (0.05, 0.5, "float"),
    "v": (1.0, 3.0, "float"),
    "mult_atr": (1.5, 6.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df, C, p, v, mult_atr, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de C barras: rango verdadero medio de la ventana de compresión.
    atr_c = tr.rolling(window=C, min_periods=C).mean()

    # Percentil rolling del ATR_c dentro de las ultimas 250 barras (sin mirar al futuro).
    window_hist = 250
    min_p = min(window_hist, max(2 * C, 30))

    def _pct_rank(arr):
        last = arr[-1]
        if np.isnan(last):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            return np.nan
        return float(np.mean(valid <= last))

    vol_pct_rank = atr_c.rolling(window=window_hist, min_periods=min_p).apply(
        _pct_rank, raw=True
    )

    compression = (vol_pct_rank <= p).astype(float)

    # Nivel de ruptura: maximo de high de las C barras previas (no incluye la barra actual).
    rolling_max_c = high.rolling(window=C, min_periods=C).max().shift(1)
    vol_mean_c = volume.rolling(window=C, min_periods=C).mean().shift(1)
    vol_ratio = volume / vol_mean_c

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_c"] = atr_c
    out["vol_pct_rank"] = vol_pct_rank
    out["compression"] = compression
    out["rolling_max_c"] = rolling_max_c
    out["vol_mean_c"] = vol_mean_c
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, C, p, v, mult_atr, max_barras):
    ind = indicators(df, C, p, v, mult_atr, max_barras)

    close = df["close"]
    volume = df["volume"]

    compression_prev = ind["compression"].shift(1).fillna(0.0) >= 1.0
    breakout_level = ind["rolling_max_c"]
    vol_threshold = ind["vol_mean_c"] * v

    raw_entry = (
        compression_prev
        & (close > breakout_level)
        & (volume > vol_threshold)
    ).fillna(False)

    atr_c = ind["atr_c"]

    n = len(df)
    close_arr = close.values
    atr_arr = atr_c.values
    raw_entry_arr = raw_entry.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_since_entry = -np.inf
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if close_arr[i] > highest_since_entry:
                highest_since_entry = close_arr[i]

            atr_val = atr_arr[i]
            if np.isnan(atr_val):
                stop_level = -np.inf
            else:
                stop_level = highest_since_entry - mult_atr * atr_val

            hit_stop = close_arr[i] < stop_level
            hit_time = bars_in_position >= max_barras

            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                highest_since_entry = -np.inf
                bars_in_position = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                highest_since_entry = close_arr[i]
                bars_in_position = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s