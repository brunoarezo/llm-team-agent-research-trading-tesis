import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),
    "slope_lag": (3, 20, "int"),
    "atr_n": (5, 30, "int"),
    "pull_min": (0.3, 2.5, "float"),
    "pull_max": (1.5, 6.0, "float"),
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


def indicators(df, trend_n, slope_lag, atr_n, pull_min, pull_max):
    close = df["close"]

    sma = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_prev = sma.shift(slope_lag)
    atr = _atr(df, atr_n)

    # Máximo de cierre de las trend_n barras ANTERIORES a la actual (excluye la barra en curso).
    rolling_max_close = close.shift(1).rolling(trend_n, min_periods=trend_n).max()

    drawdown = rolling_max_close - close
    drawdown_atr = drawdown / atr

    uptrend = (close > sma) & (sma > sma_prev)
    pullback_in_range = (drawdown_atr >= pull_min) & (drawdown_atr <= pull_max)
    turn_up = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["atr"] = atr
    out["rolling_max_close"] = rolling_max_close
    out["drawdown_atr"] = drawdown_atr
    out["uptrend"] = uptrend.astype(float)
    out["pullback_in_range"] = pullback_in_range.astype(float)
    out["turn_up"] = turn_up.astype(float)
    return out


def generate_signals(df, trend_n, slope_lag, atr_n, pull_min, pull_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, trend_n, slope_lag, atr_n, pull_min, pull_max)
    uptrend = ind["uptrend"].astype(bool)
    pullback_in_range = ind["pullback_in_range"].astype(bool)
    turn_up = ind["turn_up"].astype(bool)
    atr = ind["atr"]
    rolling_max_close = ind["rolling_max_close"]

    setup_ok = uptrend & pullback_in_range & turn_up
    valid = sma_valid = ~ind["sma"].isna() & ~atr.isna() & ~rolling_max_close.isna()
    entries_raw = setup_ok & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    stop_atr = 2.0
    hold_max = trend_n

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    target_level = np.nan
    bars_in_trade = 0

    entries_raw_vals = entries_raw.values
    close_vals = close.values
    atr_vals = atr.values
    rolling_max_vals = rolling_max_close.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close_vals[i]
            stop_level = entry_price - stop_atr * entry_atr
            hit_target = price > target_level
            hit_stop = price < stop_level
            hit_time = bars_in_trade >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                target_level = np.nan
                bars_in_trade = 0
        else:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                target_level = rolling_max_vals[i]
                bars_in_trade = 0

    return entries, exits