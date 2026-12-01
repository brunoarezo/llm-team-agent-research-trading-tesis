import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_short": (5, 30, "int"),
    "ma_long": (100, 300, "int"),
    "q_frac": (0.3, 0.9, "float"),
    "act_n": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_short, ma_long, q_frac, act_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Tendencia estructural y retroceso intradía (solo datos hasta la barra actual)
    sma_short = close.rolling(window=ma_short, min_periods=ma_short).mean()
    sma_long = close.rolling(window=ma_long, min_periods=ma_long).mean()

    # Actividad de tics: mediana calculada SOLO con barras pasadas (shift(1) evita
    # que la barra actual entre en su propia referencia de comparación)
    vol_median_prev = (
        volume.shift(1).rolling(window=act_n, min_periods=act_n).median()
    )
    vol_ratio = volume / vol_median_prev.replace(0, np.nan)

    # Rechazo del mínimo dentro del propio rango de la barra cerrada
    rng = high - low
    mid = low + 0.5 * rng
    close_vs_mid = close - mid

    trend_up = close > sma_long
    pullback = close < sma_short
    activity_collapse = volume < (q_frac * vol_median_prev)
    upper_half_close = close > mid

    entry_cond = trend_up & pullback & activity_collapse & upper_half_close

    out = pd.DataFrame(index=df.index)
    out["sma_short"] = sma_short
    out["sma_long"] = sma_long
    out["vol_median_prev"] = vol_median_prev
    out["vol_ratio"] = vol_ratio
    out["close_vs_mid"] = close_vs_mid
    out["trend_up"] = trend_up
    out["pullback"] = pullback
    out["activity_collapse"] = activity_collapse
    out["upper_half_close"] = upper_half_close
    out["entry_cond"] = entry_cond
    return out


def generate_signals(df, ma_short, ma_long, q_frac, act_n, hold_max):
    ind = indicators(df, ma_short, ma_long, q_frac, act_n, hold_max)

    close_vals = df["close"].to_numpy()
    sma_short_vals = ind["sma_short"].to_numpy()
    entry_cond_vals = ind["entry_cond"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            ss = sma_short_vals[i]
            recovered = (not np.isnan(ss)) and (close_vals[i] >= ss)
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits