import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_rango": (1.5, 4.0, "float"),
    "k_vol": (1.2, 3.5, "float"),
    "m_obj": (0.5, 4.0, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, n_atr, k_rango, k_vol, m_obj, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    vol_median = volume.rolling(window=50, min_periods=50).median().shift(1)
    vol_ratio = volume / vol_median

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_atr, k_rango, k_vol, m_obj, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_atr, k_rango, k_vol, m_obj, hold_max)
    atr = ind["atr"]
    range_ratio = ind["range_ratio"]
    close_pos = ind["close_pos"]
    vol_ratio = ind["vol_ratio"]

    m_stop = 2.0  # stop fijo en múltiplos de ATR (no libre: derivado de m_obj como referencia de riesgo)

    cond = (
        (range_ratio > k_rango)
        & (close_pos < 0.30)
        & (vol_ratio > k_vol)
    )
    cond = cond.fillna(False)

    # Señal de entrada se dispara en la barra siguiente al cierre de la barra que cumple cond
    entry_signal = cond.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    entry_signal_vals = entry_signal.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            a = entry_atr
            hit_target = (not np.isnan(a)) and (c >= entry_price + m_obj * a)
            hit_stop = (not np.isnan(a)) and (c < entry_price - m_stop * a)
            hit_time = bars_in_trade >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entry_signal_vals[i]:
            a = atr_vals[i - 1] if i > 0 else np.nan
            if not np.isnan(a):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = a
                bars_in_trade = 0

    return entries, exits