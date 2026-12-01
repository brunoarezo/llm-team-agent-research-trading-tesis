import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hi_len": (40, 180, "int"),
    "ma_len": (120, 400, "int"),
    "atr_len": (10, 60, "int"),
    "trail_atr": (2.0, 5.5, "float"),
    "max_bar_range": (1.2, 2.8, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hi_len, ma_len, atr_len, trail_atr, max_bar_range):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Máximo de cierres de las hi_len barras ANTERIORES a la actual (sin incluir la actual)
    rolling_close_high = close.shift(1).rolling(hi_len, min_periods=hi_len).max()

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    bar_range = df["high"] - df["low"]
    bar_range_over_atr = bar_range / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_close_high"] = rolling_close_high
    out["ma"] = ma
    out["bar_range_over_atr"] = bar_range_over_atr
    out["trail_stop_distance"] = trail_atr * atr
    return out


def generate_signals(df, hi_len, ma_len, atr_len, trail_atr, max_bar_range):
    close = df["close"]
    ind = indicators(df, hi_len, ma_len, atr_len, trail_atr, max_bar_range)

    atr = ind["atr"]
    rolling_close_high = ind["rolling_close_high"]
    ma = ind["ma"]
    bar_range_over_atr = ind["bar_range_over_atr"]

    valid = atr.notna() & rolling_close_high.notna() & ma.notna()

    breakout = close > rolling_close_high
    above_ma = close > ma
    not_climax = bar_range_over_atr < max_bar_range

    entries_raw = valid & breakout & above_ma & not_climax
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close_since_entry = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    entry_signal_vals = entries_raw.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                max_close_since_entry = close_vals[i]
        else:
            # actualizar máximo de cierres desde la entrada (incluye barra actual)
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            cur_atr = atr_vals[i]
            if valid_vals[i] and not np.isnan(cur_atr):
                stop_level = max_close_since_entry - trail_atr * cur_atr
                if close_vals[i] < stop_level:
                    exits.iloc[i] = True
                    in_position = False
                    max_close_since_entry = -np.inf

    return entries, exits