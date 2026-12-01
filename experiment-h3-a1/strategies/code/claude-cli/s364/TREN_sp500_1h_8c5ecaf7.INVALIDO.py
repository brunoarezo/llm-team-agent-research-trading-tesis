import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (20, 80, "int"),
    "p_min": (0.005, 0.03, "float"),
    "p_max": (0.03, 0.12, "float"),
    "k": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, m, p_min, p_max, k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    half_m = max(int(m // 2), 2)

    sma_m = close.rolling(m).mean()
    sma_m_prev = sma_m.shift(half_m)

    # Máximo de cierre de las últimas half_m barras, usando únicamente
    # información ya cerrada (ventana termina en la barra actual incluida).
    rolling_max_close = close.rolling(half_m).max()

    # Retroceso porcentual del cierre actual respecto a ese máximo reciente.
    retracement = (rolling_max_close - close) / rolling_max_close

    bar_range = (high - low).replace(0, np.nan)
    rejection_strength = (close - low) / bar_range

    rolling_min_low = low.rolling(k).min()

    out = pd.DataFrame(index=df.index)
    out["sma_m"] = sma_m
    out["sma_m_prev"] = sma_m_prev
    out["sma_slope_up"] = sma_m > sma_m_prev
    out["rolling_max_close"] = rolling_max_close
    out["retracement"] = retracement
    out["rejection_strength"] = rejection_strength
    out["rolling_min_low"] = rolling_min_low
    out["uptrend"] = close > sma_m
    return out


def generate_signals(df, m, p_min, p_max, k, hold_max):
    close = df["close"]
    ind = indicators(df, m, p_min, p_max, k, hold_max)

    uptrend = ind["uptrend"] & ind["sma_slope_up"]
    retracement = ind["retracement"]
    in_retracement_zone = (retracement >= p_min) & (retracement <= p_max)
    rejection = ind["rejection_strength"] > 0.66

    entries_raw = uptrend & in_retracement_zone & rejection
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    rolling_max_close_vals = ind["rolling_max_close"].to_numpy()
    rolling_min_low_vals = ind["rolling_min_low"].to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    in_position = False
    entry_idx = -1
    target_close = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                # Nivel de recuperación: máximo de cierre previo al retroceso,
                # ya conocido en la barra de entrada (sin mirar al futuro).
                target_close = rolling_max_close_vals[i]
                stop_level = rolling_min_low_vals[i]
        else:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target_close)) and close_vals[i] >= target_close
            hit_stop = (not np.isnan(stop_level)) and close_vals[i] < stop_level
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_close = np.nan
                stop_level = np.nan

    return entries, exits