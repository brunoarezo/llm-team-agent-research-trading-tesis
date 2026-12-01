import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "canal_bars": (10, 60, "int"),
    "hold_bars": (5, 40, "int"),
    "vol_fast": (3, 15, "int"),
    "vol_slow": (30, 80, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def indicators(df, canal_bars, hold_bars, vol_fast, vol_slow, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de los canal_bars cierres anteriores (excluye la barra actual)
    rolling_max_close = close.shift(1).rolling(window=canal_bars, min_periods=canal_bars).max()

    vol_ma_fast = volume.rolling(window=vol_fast, min_periods=vol_fast).mean()
    vol_ma_slow = volume.rolling(window=vol_slow, min_periods=vol_slow).mean()

    close_ma_100 = close.rolling(window=100, min_periods=100).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_close"] = rolling_max_close
    out["vol_ma_fast"] = vol_ma_fast
    out["vol_ma_slow"] = vol_ma_slow
    out["close_ma_100"] = close_ma_100
    out["atr14"] = atr14

    return out


def generate_signals(df, canal_bars, hold_bars, vol_fast, vol_slow, k_stop):
    close = df["close"]
    ind = indicators(df, canal_bars, hold_bars, vol_fast, vol_slow, k_stop)

    breakout = close > ind["rolling_max_close"]
    vol_participation = ind["vol_ma_fast"] > ind["vol_ma_slow"]
    trend_filter = close > ind["close_ma_100"]

    raw_entry = breakout & vol_participation & trend_filter
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    entry_atr = np.nan
    close_ma_100 = ind["close_ma_100"]
    atr14 = ind["atr14"]

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    close_ma_vals = close_ma_100.values
    atr_vals = atr14.values

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and not math.isnan(close_ma_vals[i]) and not math.isnan(atr_vals[i]):
                entries_vals[i] = True
                in_position = True
                bars_in_trade = 0
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_in_trade += 1
            price_now = close_vals[i]

            stop_trend = (not math.isnan(close_ma_vals[i])) and (price_now < close_ma_vals[i])
            stop_atr = (not math.isnan(entry_atr)) and (price_now < entry_price - k_stop * entry_atr)
            hold_exit = bars_in_trade >= hold_bars

            if stop_trend or stop_atr or hold_exit:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits