import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_n": (10, 80, "int"),
    "pullback_n": (3, 20, "int"),
    "pullback_atr": (0.3, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_n, pullback_n, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(trend_n).mean()
    sma_prev = sma.shift(trend_n)
    sma_slope = sma - sma_prev

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(trend_n).mean()

    pullback_high = high.shift(1).rolling(pullback_n).max()
    pullback_depth = pullback_high - close
    pullback_depth_atr = pullback_depth / atr

    volume_avg = volume.rolling(pullback_n).mean()

    structure_up = (close > sma) & (sma_slope > 0)
    calm = volume < volume_avg
    pullback_ok = pullback_depth_atr >= pullback_atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_slope"] = sma_slope
    out["atr"] = atr
    out["pullback_high"] = pullback_high
    out["pullback_depth_atr"] = pullback_depth_atr
    out["volume_avg"] = volume_avg
    out["structure_up"] = structure_up
    out["calm"] = calm
    out["pullback_ok"] = pullback_ok
    return out


def generate_signals(df, trend_n, pullback_n, pullback_atr, hold_max):
    ind = indicators(df, trend_n, pullback_n, pullback_atr, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    sma = ind["sma"].to_numpy()
    structure_up = ind["structure_up"].to_numpy()
    calm = ind["calm"].to_numpy()
    pullback_ok = ind["pullback_ok"].to_numpy()
    pullback_high = ind["pullback_high"].to_numpy()

    in_position = False
    entry_index = -1
    ref_high = np.nan

    for i in range(n):
        if not in_position:
            if (
                structure_up[i]
                and pullback_ok[i]
                and calm[i]
                and not np.isnan(pullback_high[i])
                and not np.isnan(sma[i])
                and not np.isnan(close[i])
            ):
                entries.iat[i] = True
                in_position = True
                entry_index = i
                ref_high = pullback_high[i]
        else:
            bars_held = i - entry_index
            exit_now = False

            if not np.isnan(close[i]):
                if close[i] > ref_high:
                    exit_now = True
                if not np.isnan(sma[i]) and close[i] < sma[i]:
                    exit_now = True

            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iat[i] = True
                in_position = False
                entry_index = -1
                ref_high = np.nan

    return entries, exits