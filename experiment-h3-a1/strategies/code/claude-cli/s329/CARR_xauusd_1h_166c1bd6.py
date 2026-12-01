import pandas as pd
import numpy as np

PARAM_SPACE = {
    "L": (200, 600, "int"),
    "trend_len": (30, 80, "int"),
    "rsi_len": (5, 20, "int"),
    "rsi_entry": (20, 40, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, L, trend_len, rsi_len, rsi_entry, hold_max):
    close = df["close"]

    sma_regime = close.rolling(L, min_periods=L).mean()
    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_len, min_periods=rsi_len, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_len, min_periods=rsi_len, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)

    out = pd.DataFrame(index=df.index)
    out["sma_regime"] = sma_regime
    out["sma_trend"] = sma_trend
    out["rsi"] = rsi
    out["above_regime"] = close > sma_regime
    out["below_trend"] = close < sma_trend
    return out


def generate_signals(df, L, trend_len, rsi_len, rsi_entry, hold_max):
    ind = indicators(df, L, trend_len, rsi_len, rsi_entry, hold_max)
    close = df["close"]

    entries_raw = (
        (close > ind["sma_regime"])
        & (ind["rsi"] < rsi_entry)
        & (close < ind["sma_trend"])
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    rsi_exit_level = 55.0

    in_position = False
    bars_in_trade = 0

    rsi_vals = ind["rsi"].to_numpy()
    close_vals = close.to_numpy()
    regime_vals = ind["sma_regime"].to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            regime_break = not np.isnan(regime_vals[i]) and close_vals[i] < regime_vals[i]
            rsi_exit = rsi_vals[i] > rsi_exit_level
            time_exit = bars_in_trade >= hold_max

            if regime_break or rsi_exit or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits