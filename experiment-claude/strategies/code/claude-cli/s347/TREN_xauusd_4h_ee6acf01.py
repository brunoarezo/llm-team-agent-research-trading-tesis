import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 120, "int"),
    "fast_len": (5, 25, "int"),
    "structure_len": (5, 25, "int"),
    "disp_atr": (0.5, 2.5, "float"),
    "hold_max": (5, 30, "int"),
}


def _atr(df, length):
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


def indicators(df, trend_len, fast_len, structure_len, disp_atr, hold_max):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    sma_fast = close.rolling(fast_len, min_periods=fast_len).mean()
    atr28 = _atr(df, 28)

    recent_low = low.rolling(structure_len, min_periods=structure_len).min()
    prior_low = recent_low.shift(structure_len)

    displacement = (sma_fast - close) / atr28

    trend_intact = (close > sma_trend) & (recent_low > prior_low)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "sma_fast": sma_fast,
            "atr28": atr28,
            "recent_low": recent_low,
            "prior_low": prior_low,
            "displacement": displacement,
            "trend_intact": trend_intact.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_len, fast_len, structure_len, disp_atr, hold_max):
    ind = indicators(df, trend_len, fast_len, structure_len, disp_atr, hold_max)

    close = df["close"]
    sma_trend = ind["sma_trend"]
    sma_fast = ind["sma_fast"]
    trend_intact = ind["trend_intact"] > 0.5
    displacement = ind["displacement"]

    valid = sma_trend.notna() & sma_fast.notna() & displacement.notna()

    entry_condition = (
        valid
        & trend_intact
        & (displacement > disp_atr)
        & (close > sma_trend)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    sma_trend_vals = sma_trend.values
    sma_fast_vals = sma_fast.values
    entry_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            displacement_closed = close_vals[i] > sma_fast_vals[i]
            trend_broken = close_vals[i] < sma_trend_vals[i]
            time_exceeded = bars_held >= hold_max

            if displacement_closed or trend_broken or time_exceeded:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits