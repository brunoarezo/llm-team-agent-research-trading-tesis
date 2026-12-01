import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_low": (0.05, 0.5, "float"),
    "range_n": (10, 60, "int"),
    "atr_mult": (1.0, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, pct_low, range_n, atr_mult, hold_max):
    atr = _atr(df, atr_n)

    # Umbral de compresión: percentil pct_low del propio ATR, calculado
    # únicamente con valores pasados y presentes (rolling, sin centrar).
    atr_threshold = atr.rolling(250, min_periods=100).quantile(pct_low)

    # Nivel de ruptura: máximo de las range_n barras ANTERIORES (excluye la
    # barra actual mediante el shift).
    breakout_level = df["high"].rolling(range_n, min_periods=range_n).max().shift(1)

    # Nivel que define el tercio superior de la propia barra.
    upper_third_level = df["high"] - 0.33 * (df["high"] - df["low"])

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    out["breakout_level"] = breakout_level
    out["upper_third_level"] = upper_third_level
    out["compression_flag"] = (atr < atr_threshold).astype(float)
    return out


def generate_signals(df, atr_n, pct_low, range_n, atr_mult, hold_max):
    ind = indicators(df, atr_n, pct_low, range_n, atr_mult, hold_max)

    # La compresión debe estar confirmada en la barra PREVIA (barras cerradas).
    compression_prev = ind["compression_flag"].shift(1).fillna(0).astype(bool)

    breakout_up = df["close"] > ind["breakout_level"]
    upper_third = df["close"] > ind["upper_third_level"]

    raw_entries = (compression_prev & breakout_up & upper_third).fillna(False).to_numpy()

    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    max_since_entry = -np.inf
    bars_in_pos = 0

    for t in range(n):
        if in_position:
            bars_in_pos += 1
            if high_arr[t] > max_since_entry:
                max_since_entry = high_arr[t]

            stop_level = max_since_entry - atr_mult * atr_arr[t]
            hit_stop = (not np.isnan(stop_level)) and (close_arr[t] < stop_level)
            time_out = bars_in_pos >= hold_max

            if hit_stop or time_out:
                exits[t] = True
                in_position = False
        else:
            if raw_entries[t]:
                in_position = True
                entries[t] = True
                max_since_entry = high_arr[t]
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits