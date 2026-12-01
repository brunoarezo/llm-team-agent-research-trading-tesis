import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (20, 80, "int"),
    "pullback_min_atr": (0.2, 1.5, "float"),
    "pullback_max_atr": (1.5, 4.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, length=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def indicators(df, trend_len, pullback_min_atr, pullback_max_atr, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    slope_lag = max(trend_len // 4, 1)
    sma_trend_prev = sma_trend.shift(slope_lag)
    sma_slope_up = sma_trend > sma_trend_prev

    win = max(trend_len // 2, 1)
    # máximo de close de las últimas `win` barras cerradas, sin incluir la barra actual
    rolling_high = close.shift(1).rolling(win, min_periods=win).max()

    atr14 = _atr(df, 14)

    pullback_atr = (rolling_high - close) / atr14

    uptrend_structure = (close > sma_trend) & sma_slope_up
    shallow_pullback = (pullback_atr >= pullback_min_atr) & (pullback_atr <= pullback_max_atr)
    stall_confirm = (close > df["open"]) | (close > close.shift(1))

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["sma_slope_up"] = sma_slope_up.astype(float)
    out["rolling_high"] = rolling_high
    out["atr14"] = atr14
    out["pullback_atr"] = pullback_atr
    out["uptrend_structure"] = uptrend_structure.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["stall_confirm"] = stall_confirm.astype(float)

    return out


def generate_signals(df, trend_len, pullback_min_atr, pullback_max_atr, hold_max):
    ind = indicators(df, trend_len, pullback_min_atr, pullback_max_atr, hold_max)
    close = df["close"]

    entry_condition = (
        (ind["uptrend_structure"] > 0)
        & (ind["shallow_pullback"] > 0)
        & (ind["stall_confirm"] > 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sma_trend = ind["sma_trend"].values
    rolling_high = ind["rolling_high"].values
    close_vals = close.values
    entry_cond_vals = entry_condition.values

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                in_position = True
                entry_idx = i
                target_level = rolling_high[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target_level)) and (close_vals[i] > target_level)
            broke_structure = (not np.isnan(sma_trend[i])) and (close_vals[i] < sma_trend[i])
            time_stop = bars_held >= hold_max

            if hit_target or broke_structure or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan

    return entries, exits