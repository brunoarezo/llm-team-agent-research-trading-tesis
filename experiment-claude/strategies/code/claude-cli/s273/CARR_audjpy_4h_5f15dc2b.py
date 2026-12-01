import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (60, 220, "int"),
    "n_rsi": (7, 21, "int"),
    "rsi_buy": (38.0, 52.0, "float"),
    "rsi_exit": (55.0, 75.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_trend, n_rsi, rsi_buy, rsi_exit, hold_max):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n_rsi, adjust=False, min_periods=n_rsi).mean()
    avg_loss = loss.ewm(alpha=1.0 / n_rsi, adjust=False, min_periods=n_rsi).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)

    n_struct = max(int(n_trend // 4), 1)
    rolling_low = low.rolling(n_struct, min_periods=n_struct).min().shift(1)

    was_above_50 = (rsi > 50.0).rolling(10, min_periods=1).max().astype(bool)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["rsi"] = rsi
    out["rolling_low_prev"] = rolling_low
    out["was_above_50_recent"] = was_above_50
    out["above_trend"] = close > sma_trend
    out["above_struct_low"] = close > rolling_low
    return out


def generate_signals(df, n_trend, n_rsi, rsi_buy, rsi_exit, hold_max):
    close = df["close"]
    ind = indicators(df, n_trend, n_rsi, rsi_buy, rsi_exit, hold_max)

    rsi = ind["rsi"]
    sma_trend = ind["sma_trend"]
    above_trend = ind["above_trend"]
    above_struct_low = ind["above_struct_low"]

    rsi_prev_above_50 = ind["was_above_50_recent"].shift(1).fillna(False).astype(bool)
    rsi_cross_down = rsi < rsi_buy

    raw_entry = (
        above_trend.fillna(False)
        & rsi_cross_down.fillna(False)
        & rsi_prev_above_50
        & above_struct_low.fillna(False)
    )

    valid = sma_trend.notna() & rsi.notna() & ind["rolling_low_prev"].notna()
    raw_entry = raw_entry & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    rsi_vals = rsi.values
    sma_vals = sma_trend.values
    close_vals = close.values
    entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False
            if not np.isnan(rsi_vals[i]) and rsi_vals[i] > rsi_exit:
                exit_now = True
            if not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                exit_now = True
            if bars_in_trade >= hold_max:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits