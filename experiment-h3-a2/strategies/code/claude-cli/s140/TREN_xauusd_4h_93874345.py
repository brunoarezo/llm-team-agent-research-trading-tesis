import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 80, "int"),
    "atr_n": (7, 40, "int"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, n_break, atr_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rolling_high = high.rolling(n_break).max().shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n).mean()

    running_max_since_signal = close.expanding().max()
    trailing_stop = running_max_since_signal - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["atr"] = atr
    out["trailing_stop"] = trailing_stop
    return out


def generate_signals(df, n_break, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    rolling_high = high.rolling(n_break).max().shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n).mean()

    entries = (close > rolling_high) & rolling_high.notna() & atr.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = np.nan

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                peak_close = close_vals[i]
        else:
            if close_vals[i] > peak_close:
                peak_close = close_vals[i]
            current_atr = atr_vals[i]
            if not np.isnan(current_atr):
                stop_level = peak_close - atr_mult * current_atr
                if close_vals[i] < stop_level:
                    exits.iloc[i] = True
                    in_position = False
                    peak_close = np.nan
            if entries_vals[i] and in_position:
                if close_vals[i] > peak_close:
                    peak_close = close_vals[i]

    entries = entries & ~exits

    return entries, exits