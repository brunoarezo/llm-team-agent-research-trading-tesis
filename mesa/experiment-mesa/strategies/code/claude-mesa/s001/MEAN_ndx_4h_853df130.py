import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 50, "int"),
    "k_atr": (0.6, 1.4, "float"),
    "trend_len": (50, 110, "int"),
}


def _atr(df, length=20):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=length, min_periods=length).mean()


def indicators(df, ma_len, k_atr, trend_len):
    close = df["close"]

    sma_entry = close.rolling(window=ma_len, min_periods=ma_len).mean()
    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()
    atr20 = _atr(df, 20)

    lower_band = sma_entry - k_atr * atr20
    deviation = close - sma_entry

    out = pd.DataFrame(index=df.index)
    out["sma_entry"] = sma_entry
    out["sma_trend"] = sma_trend
    out["atr20"] = atr20
    out["lower_band"] = lower_band
    out["deviation"] = deviation
    return out


def generate_signals(df, ma_len, k_atr, trend_len):
    close = df["close"]
    ind = indicators(df, ma_len, k_atr, trend_len)

    sma_entry = ind["sma_entry"]
    sma_trend = ind["sma_trend"]
    lower_band = ind["lower_band"]
    atr20 = ind["atr20"]

    valid = sma_entry.notna() & sma_trend.notna() & atr20.notna()

    cond_dev = close < lower_band
    cond_trend = close > sma_trend
    entry_signal = valid & cond_dev & cond_trend

    exit_signal_mean = valid & (close >= sma_entry)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    max_hold = 45
    stop_mult = 4.0

    entry_sig_vals = entry_signal.values
    exit_sig_vals = exit_signal_mean.values
    close_vals = close.values
    atr_vals = atr20.values

    for i in range(n - 1):
        if not in_position:
            if entry_sig_vals[i]:
                # señal en barra i, se ejecuta en apertura de i+1
                entries.iloc[i + 1] = True
                in_position = True
                entry_idx = i + 1
                entry_price = close_vals[i + 1] if i + 1 < n else np.nan
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            stop_hit = False
            if not np.isnan(entry_atr):
                stop_level = entry_price - stop_mult * entry_atr
                stop_hit = close_vals[i] <= stop_level

            time_hit = bars_held >= max_hold

            if exit_sig_vals[i] or stop_hit or time_hit:
                exits.iloc[i + 1] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits