import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (10, 40, "int"),          # ventana para ATR y SMA
    "k": (0.8, 2.5, "float"),      # multiplicador de banda de entrada
    "stop_k": (2.0, 4.5, "float"), # multiplicador de banda de stop lógico
    "hold_max": (4, 24, "int"),    # barras máximas en posición
}


def indicators(df, n, k, stop_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1, skipna=True)

    atr = true_range.rolling(n, min_periods=n).mean()
    sma_close = close.rolling(n, min_periods=n).mean()

    lower_band = sma_close - k * atr
    stop_band = sma_close - stop_k * atr
    bar_range = high - low
    range_expansion = (bar_range > atr).astype(float)

    raw_entry = ((close < lower_band) & (bar_range > atr)).fillna(False).astype(float)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "sma_close": sma_close,
            "lower_band": lower_band,
            "stop_band": stop_band,
            "bar_range": bar_range,
            "range_expansion": range_expansion,
            "raw_entry": raw_entry,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, stop_k, hold_max):
    ind = indicators(df, n, k, stop_k, hold_max)
    close = df["close"].to_numpy()
    sma = ind["sma_close"].to_numpy()
    stop_band = ind["stop_band"].to_numpy()
    raw_entry = ind["raw_entry"].to_numpy().astype(bool)

    n_bars = len(df)
    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            c = close[i]
            s = sma[i]
            sb = stop_band[i]

            valid_sma = not np.isnan(s)
            valid_stop = not np.isnan(sb)

            hit_target = valid_sma and c > s
            hit_stop = valid_stop and c < sb
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits