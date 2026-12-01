import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (15, 90, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "atr_len": (10, 60, "int"),
    "chandelier_mult": (1.5, 5.0, "float"),
    "max_hold": (12, 150, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, lookback, range_mult, atr_len, chandelier_mult, max_hold):
    true_range = _true_range(df)

    # ATR calculado hasta la barra PREVIA (excluye la barra actual)
    atr_prev = true_range.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    # Máximo de los máximos de las `lookback` barras previas (excluida la actual)
    rolling_high_prev = df["high"].rolling(lookback, min_periods=lookback).max().shift(1)

    range_threshold = range_mult * atr_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_prev"] = atr_prev
    out["rolling_high_prev"] = rolling_high_prev
    out["range_threshold"] = range_threshold
    out["breakout_margin"] = df["close"] - rolling_high_prev
    out["range_expansion_margin"] = true_range - range_threshold
    return out


def generate_signals(df, lookback, range_mult, atr_len, chandelier_mult, max_hold):
    ind = indicators(df, lookback, range_mult, atr_len, chandelier_mult, max_hold)

    breakout_cond = df["close"] > ind["rolling_high_prev"]
    expansion_cond = ind["true_range"] > ind["range_threshold"]
    valid = ind["rolling_high_prev"].notna() & ind["atr_prev"].notna()

    entry_signal = breakout_cond & expansion_cond & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr_arr = ind["atr_prev"].to_numpy()
    close_arr = df["close"].to_numpy()
    entry_arr = entry_signal.to_numpy()

    in_position = False
    bars_in_pos = 0
    max_close_since_entry = -np.inf

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close_arr[i] > max_close_since_entry:
                max_close_since_entry = close_arr[i]

            atr_i = atr_arr[i]
            chandelier_stop = (
                max_close_since_entry - chandelier_mult * atr_i
                if not np.isnan(atr_i)
                else -np.inf
            )

            should_exit = (close_arr[i] < chandelier_stop) or (bars_in_pos >= max_hold)

            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                max_close_since_entry = -np.inf
                continue

        if (not in_position) and entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_pos = 0
            max_close_since_entry = close_arr[i]

    return entries, exits