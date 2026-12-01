import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "k_std": (1.0, 3.0, "float"),
    "trend_n": (20, 100, "int"),
    "flat_max": (0.05, 0.5, "float"),
    "hold_max": (5, 50, "int"),
}


def indicators(df, ma_n, k_std, trend_n, flat_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media y desviación cortas para la banda de reversión
    sma_short = close.rolling(ma_n).mean()
    std_short = close.rolling(ma_n).std()
    lower_band = sma_short - k_std * std_short

    # Media larga para medir la pendiente (filtro de tendencia plana)
    sma_trend = close.rolling(trend_n).mean()
    trend_lb = max(trend_n // 4, 5)  # lookback derivado de trend_n, no es un parámetro libre
    trend_slope = (sma_trend - sma_trend.shift(trend_lb)).abs()

    # ATR(14) para normalizar la pendiente de la tendencia
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    flat_ratio = trend_slope / atr14.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "sma_short": sma_short,
            "std_short": std_short,
            "lower_band": lower_band,
            "sma_trend": sma_trend,
            "trend_slope": trend_slope,
            "atr14": atr14,
            "flat_ratio": flat_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k_std, trend_n, flat_max, hold_max):
    ind = indicators(df, ma_n, k_std, trend_n, flat_max, hold_max)

    close = df["close"]
    sma_short = ind["sma_short"]
    lower_band = ind["lower_band"]
    flat_ratio = ind["flat_ratio"]

    valid = lower_band.notna() & flat_ratio.notna() & sma_short.notna()
    raw_entry = valid & (close < lower_band) & (flat_ratio < flat_max)

    n = len(df)
    close_vals = close.values
    sma_vals = sma_short.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            sma_i = sma_vals[i]
            reverted = (not np.isnan(sma_i)) and close_vals[i] > sma_i
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits