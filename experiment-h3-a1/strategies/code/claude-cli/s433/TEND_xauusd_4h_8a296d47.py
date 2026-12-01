import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "breakout_len": (20, 150, "int"),
    "trend_ma": (80, 350, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, breakout_len, trend_ma, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Máximo de los cierres de las breakout_len barras previas (sin la actual)
    rolling_high_close = close.shift(1).rolling(window=breakout_len, min_periods=breakout_len).max()

    # Media móvil de tendencia
    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    # ATR(24) clásico (Wilder-like usando media simple de true range)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr24 = true_range.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high_close"] = rolling_high_close
    out["trend_sma"] = trend_sma
    out["atr24"] = atr24
    out["atr_stop_dist"] = atr24 * atr_mult
    return out


def generate_signals(df, breakout_len, trend_ma, atr_mult):
    close = df["close"]
    ind = indicators(df, breakout_len, trend_ma, atr_mult)

    rolling_high_close = ind["rolling_high_close"]
    trend_sma = ind["trend_sma"]
    atr24 = ind["atr24"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_peak = -np.inf

    close_vals = close.values
    rh_vals = rolling_high_close.values
    sma_vals = trend_sma.values
    atr_vals = atr24.values

    for i in range(n):
        c = close_vals[i]
        if not in_position:
            rh = rh_vals[i]
            sma = sma_vals[i]
            if (
                not math.isnan(rh)
                and not math.isnan(sma)
                and not math.isnan(atr_vals[i])
                and c > rh
                and c > sma
            ):
                entries.iloc[i] = True
                in_position = True
                running_peak = c
        else:
            running_peak = max(running_peak, c)
            atr = atr_vals[i]
            sma = sma_vals[i]
            trailing_stop_hit = (
                not math.isnan(atr) and c < (running_peak - atr_mult * atr)
            )
            trend_lost = not math.isnan(sma) and c < sma

            if trailing_stop_hit or trend_lost:
                exits.iloc[i] = True
                in_position = False
                running_peak = -np.inf

    return entries, exits