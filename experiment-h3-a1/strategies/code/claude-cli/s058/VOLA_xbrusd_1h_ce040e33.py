import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "squeeze_ratio": (0.3, 0.9, "float"),
    "breakout_len": (10, 60, "int"),
    "trail_atr": (1.0, 5.0, "float"),
}


def indicators(df, atr_len, squeeze_ratio, breakout_len, trail_atr):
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

    atr_short = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_long = tr.rolling(atr_len * 4, min_periods=atr_len * 4).mean()
    vol_ratio = atr_short / atr_long

    rolling_high = high.rolling(breakout_len, min_periods=breakout_len).max()
    rolling_low = low.rolling(breakout_len, min_periods=breakout_len).min()

    out = pd.DataFrame(
        {
            "atr_short": atr_short,
            "atr_long": atr_long,
            "vol_ratio": vol_ratio,
            "rolling_high": rolling_high,
            "rolling_low": rolling_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, squeeze_ratio, breakout_len, trail_atr):
    ind = indicators(df, atr_len, squeeze_ratio, breakout_len, trail_atr)
    close = df["close"]

    # Todo lo que se usa para decidir la ruptura y el estado de compresión
    # se calcula con datos hasta la barra anterior (shift(1)) para no mirar
    # el propio rango que se está evaluando.
    prev_high_level = ind["rolling_high"].shift(1)
    prev_low_level = ind["rolling_low"].shift(1)
    prev_squeeze = (ind["vol_ratio"] < squeeze_ratio).shift(1).fillna(False)

    breakout_up = (close > prev_high_level).fillna(False)
    raw_entry = (prev_squeeze.astype(bool) & breakout_up).to_numpy()
    range_exit = (close < prev_low_level).fillna(False).to_numpy()

    atr_short = ind["atr_short"].to_numpy()
    close_vals = close.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    trade_high = -np.inf

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                in_position = True
                trade_high = close_vals[i]
                entries[i] = True
        else:
            if close_vals[i] > trade_high:
                trade_high = close_vals[i]

            trail_hit = False
            atr_i = atr_short[i]
            if not np.isnan(atr_i):
                trail_level = trade_high - trail_atr * atr_i
                if close_vals[i] < trail_level:
                    trail_hit = True

            if range_exit[i] or trail_hit:
                exits[i] = True
                in_position = False
                trade_high = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits