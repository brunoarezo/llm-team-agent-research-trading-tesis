import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_long": (20, 100, "int"),
    "n_slope": (5, 30, "int"),
    "atr_period": (7, 28, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "t_atr": (0.8, 3.0, "float"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / atr_period, min_periods=atr_period, adjust=False).mean()


def indicators(df, n_long, n_slope, atr_period, k_atr, t_atr):
    close = df["close"]

    sma_long = close.rolling(n_long, min_periods=n_long).mean()
    sma_long_past = sma_long.shift(n_slope)
    slope_up = sma_long > sma_long_past

    atr = _atr(df, atr_period)

    # Máximo de las últimas n_long barras, usando solo información hasta la
    # barra anterior (no incluye la barra actual) para evitar look-ahead.
    rolling_max_prev = close.shift(1).rolling(n_long, min_periods=n_long).max()

    pullback_dist = rolling_max_prev - close
    pullback_threshold = k_atr * atr
    is_pullback = pullback_dist >= pullback_threshold

    resumption = close > close.shift(1)

    target_price = close + t_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_long_past"] = sma_long_past
    out["slope_up"] = slope_up.astype(float)
    out["atr"] = atr
    out["rolling_max_prev"] = rolling_max_prev
    out["pullback_dist"] = pullback_dist
    out["pullback_threshold"] = pullback_threshold
    out["is_pullback"] = is_pullback.astype(float)
    out["resumption"] = resumption.astype(float)
    out["target_price"] = target_price
    return out


def generate_signals(df, n_long, n_slope, atr_period, k_atr, t_atr):
    close = df["close"]
    ind = indicators(df, n_long, n_slope, atr_period, k_atr, t_atr)

    trend_up = ind["slope_up"].astype(bool)
    is_pullback = ind["is_pullback"].astype(bool)
    resumption = ind["resumption"].astype(bool)

    valid = ind["sma_long"].notna() & ind["sma_long_past"].notna() & ind["atr"].notna() & ind["rolling_max_prev"].notna()

    entries = trend_up & is_pullback & resumption & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hold_max = 4 * n_long  # ventana máxima de retención, ligada a la escala de tendencia usada

    in_position = False
    entry_price = np.nan
    entry_target = np.nan
    bars_held = 0

    close_vals = close.values
    sma_vals = ind["sma_long"].values
    target_vals = ind["target_price"].values
    entries_vals = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            sma = sma_vals[i]
            hit_target = c >= entry_target
            below_sma = (not np.isnan(sma)) and (c < sma)
            timed_out = bars_held >= hold_max
            if hit_target or below_sma or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_target = np.nan
                bars_held = 0
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_target = target_vals[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits