import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (30, 150, "int"),
    "n_salida": (10, 60, "int"),
    "n_lento": (50, 250, "int"),
    "stop_atr": (2.0, 6.0, "float"),
}


def indicators(df, n_canal, n_salida, n_lento, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()
    donchian_low_exit = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    sma_lento = close.rolling(window=n_lento, min_periods=n_lento).mean()
    n_slope = max(int(n_lento // 4), 1)
    sma_lento_prev = sma_lento.shift(n_slope)
    slope_up = sma_lento > sma_lento_prev

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            (prev_high - prev_low),
            (prev_high - prev_close).abs(),
            (prev_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_lento"] = sma_lento
    out["sma_lento_prev"] = sma_lento_prev
    out["slope_up"] = slope_up.astype(float)
    out["atr14"] = atr
    return out


def generate_signals(df, n_canal, n_salida, n_lento, stop_atr):
    ind = indicators(df, n_canal, n_salida, n_lento, stop_atr)
    close = df["close"]

    entries = (close > ind["donchian_high"]) & (ind["slope_up"] > 0.5)
    entries = entries.fillna(False)

    exit_channel = close < ind["donchian_low_exit"]
    exit_channel = exit_channel.fillna(False)

    atr = ind["atr14"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = np.nan

    close_vals = close.values
    entries_vals = entries.values
    exit_channel_vals = exit_channel.values
    atr_vals = atr.values

    for i in range(n):
        if in_position:
            if close_vals[i] > running_max or np.isnan(running_max):
                running_max = close_vals[i]

            trailing_stop_hit = False
            if not np.isnan(atr_vals[i]) and not np.isnan(running_max):
                trailing_stop_hit = close_vals[i] < (running_max - stop_atr * atr_vals[i])

            if exit_channel_vals[i] or trailing_stop_hit:
                exits.iloc[i] = True
                in_position = False
                running_max = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                running_max = close_vals[i]

    return entries, exits