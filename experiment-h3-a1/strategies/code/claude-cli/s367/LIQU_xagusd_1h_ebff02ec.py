import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "rango_mult": (1.2, 3.5, "float"),
    "look_back": (5, 30, "int"),
    "absorb_pct": (0.5, 0.9, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, atr_len, rango_mult, look_back, absorb_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    bar_range = (high - low)
    rango_amplio = bar_range > (rango_mult * atr)

    low_min_lookback = low.rolling(window=look_back, min_periods=look_back).min()
    es_minimo_lookback = low <= low_min_lookback

    bajista = low < low.shift(1)

    denom = bar_range.replace(0, np.nan)
    absorcion_ratio = (close - low) / denom

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["rango_amplio"] = rango_amplio.astype(float)
    out["bajista"] = bajista.astype(float)
    out["es_minimo_lookback"] = es_minimo_lookback.astype(float)
    out["absorcion_ratio"] = absorcion_ratio
    out["signal_high"] = high
    out["signal_low"] = low

    return out


def generate_signals(df, atr_len, rango_mult, look_back, absorb_pct, hold_bars):
    ind = indicators(df, atr_len, rango_mult, look_back, absorb_pct, hold_bars)

    rango_amplio = ind["rango_amplio"] > 0.5
    bajista = ind["bajista"] > 0.5
    es_minimo_lookback = ind["es_minimo_lookback"] > 0.5
    absorcion = ind["absorcion_ratio"] > absorb_pct

    señal = rango_amplio & bajista & es_minimo_lookback & absorcion
    señal = señal.fillna(False)

    entries = señal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"]

    signal_high = ind["signal_high"].where(señal)
    signal_low = ind["signal_low"].where(señal)

    active_high = np.nan
    active_low = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sig_high_arr = signal_high.to_numpy()
    sig_low_arr = signal_low.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cond_a = close_arr[i] > active_high
            cond_b = bars_in_trade >= hold_bars
            cond_c = close_arr[i] < active_low
            if cond_a or cond_b or cond_c:
                exits_arr[i] = True
                in_position = False
                active_high = np.nan
                active_low = np.nan
                bars_in_trade = 0

        if entries_arr[i] and not in_position:
            # señal se generó en la barra anterior (i-1)
            if i > 0 and not np.isnan(sig_high_arr[i - 1]):
                active_high = sig_high_arr[i - 1]
                active_low = sig_low_arr[i - 1]
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits