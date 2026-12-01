import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 40, "int"),
    "compress_mult": (0.4, 1.2, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "target_atr": (1.5, 6.0, "float"),
    "max_hold": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, range_n, compress_mult, stop_atr, target_atr, max_hold):
    tr = _true_range(df)

    atr_100 = tr.rolling(window=100, min_periods=100).mean()
    atr_14 = tr.rolling(window=14, min_periods=14).mean()

    # Rango verdadero medio de las range_n barras cerradas anteriores (excluye la actual)
    avg_range_prev = tr.rolling(window=range_n, min_periods=range_n).mean().shift(1)

    # Compresión: el rango medio reciente está por debajo de compress_mult * ATR(100)
    compression = avg_range_prev < (compress_mult * atr_100)

    # Máximo de las range_n barras cerradas anteriores a la actual (excluye la actual)
    prior_high = df["high"].rolling(window=range_n, min_periods=range_n).max().shift(1)

    breakout = df["close"] > prior_high

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_100"] = atr_100
    out["atr_14"] = atr_14
    out["avg_range_prev"] = avg_range_prev
    out["prior_high"] = prior_high
    out["compression"] = compression.astype(float)
    out["breakout"] = breakout.astype(float)
    return out


def generate_signals(df, range_n, compress_mult, stop_atr, target_atr, max_hold):
    ind = indicators(df, range_n, compress_mult, stop_atr, target_atr, max_hold)

    valid = ind["atr_100"].notna() & ind["avg_range_prev"].notna() & ind["prior_high"].notna()

    raw_entry = (ind["compression"] > 0.5) & (ind["breakout"] > 0.5) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr14 = ind["atr_14"].values
    raw_entry_arr = raw_entry.values

    in_position = False
    entry_idx = -1
    stop_price = np.nan
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i] and not np.isnan(atr14[i]):
                entry_price = close[i]
                atr_val = atr14[i]
                stop_price = entry_price - stop_atr * atr_val
                target_price = entry_price + target_atr * atr_val
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            hit_stop = low[i] <= stop_price
            hit_target = high[i] >= target_price
            forced = bars_held >= max_hold

            if hit_stop or hit_target or forced:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                stop_price = np.nan
                target_price = np.nan

    return entries, exits