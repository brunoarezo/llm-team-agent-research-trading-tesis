import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "tendencia_n": (10, 60, "int"),
    "salida_n": (5, 40, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def indicators(df, canal_n, tendencia_n, salida_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = close.shift(1).rolling(canal_n).max()
    donchian_low_exit = close.shift(1).rolling(salida_n).min()

    trend_ma = close.rolling(tendencia_n).mean()
    trend_ma_prev = trend_ma.shift(tendencia_n)
    trend_slope = trend_ma - trend_ma_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    stop_distance = atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_ma"] = trend_ma
    out["trend_ma_prev"] = trend_ma_prev
    out["trend_slope"] = trend_slope
    out["atr"] = atr
    out["stop_distance"] = stop_distance
    return out


def generate_signals(df, canal_n, tendencia_n, salida_n, atr_mult):
    ind = indicators(df, canal_n, tendencia_n, salida_n, atr_mult)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    slope_up = ind["trend_slope"] > 0
    exit_channel = close < ind["donchian_low_exit"]

    valid = (
        ind["donchian_high"].notna()
        & ind["trend_slope"].notna()
        & ind["atr"].notna()
        & ind["donchian_low_exit"].notna()
    )

    entry_signal = (breakout & slope_up & valid).to_numpy()
    exit_channel_signal = exit_channel.fillna(False).to_numpy()
    stop_distance = ind["stop_distance"].to_numpy()
    close_arr = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                stop_level = close_arr[i] - stop_distance[i]
        else:
            hard_stop_hit = (
                close_arr[i] < stop_level if not np.isnan(stop_level) else False
            )
            if exit_channel_signal[i] or hard_stop_hit:
                exits[i] = True
                in_position = False
                stop_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits