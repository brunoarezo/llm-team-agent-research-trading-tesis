import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "k_ret": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, n_tend, atr_n, k_ret, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma = close.rolling(n_tend).mean()
    sma_slope_up = sma > sma.shift(n_tend)
    uptrend = (close > sma) & sma_slope_up

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Máximo de las n_tend barras cerradas previas a la actual (excluye la barra actual)
    rolling_max_prev = high.shift(1).rolling(n_tend).max()

    retracement_level = rolling_max_prev - k_ret * atr
    bullish_bar = close > open_

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["uptrend"] = uptrend.astype(float)
    out["atr"] = atr
    out["rolling_max_prev"] = rolling_max_prev
    out["retracement_level"] = retracement_level
    out["bullish_bar"] = bullish_bar.astype(float)
    return out


def generate_signals(df, n_tend, atr_n, k_ret, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ind = indicators(df, n_tend, atr_n, k_ret, hold_max, stop_atr)
    sma = ind["sma"]
    uptrend = ind["uptrend"] > 0.5
    atr = ind["atr"]
    rolling_max_prev = ind["rolling_max_prev"]
    retracement_level = ind["retracement_level"]
    bullish_bar = ind["bullish_bar"] > 0.5

    valid = sma.notna() & atr.notna() & rolling_max_prev.notna()

    entry_signal = (
        uptrend
        & valid
        & (close < retracement_level)
        & bullish_bar
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    entry_ref_max = np.nan
    bars_held = 0

    close_arr = close.values
    entry_signal_arr = entry_signal.values
    atr_arr = atr.values
    rolling_max_prev_arr = rolling_max_prev.values

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_arr[i]

            target_hit = c > entry_ref_max
            stop_hit = c < (entry_price - stop_atr * entry_atr)
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                entry_ref_max = np.nan
                bars_held = 0
        else:
            if entry_signal_arr[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                entry_ref_max = rolling_max_prev_arr[i]
                bars_held = 0

    return entries, exits