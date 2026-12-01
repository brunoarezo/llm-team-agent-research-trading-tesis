import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rsi_n": (3, 14, "int"),
    "trend_n": (100, 300, "int"),
    "rsi_buy": (15.0, 40.0, "float"),
    "rsi_sell": (50.0, 75.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, rsi_n, trend_n, rsi_buy, rsi_sell, hold_max):
    close = df["close"]
    rsi = _rsi(close, rsi_n)
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    # máximo de las 5 barras previas (sin incluir la actual), solo pasado
    prior_high5 = close.shift(1).rolling(5, min_periods=5).max()

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["sma_trend"] = sma_trend
    out["prior_high5"] = prior_high5
    out["trend_ok"] = (close > sma_trend).astype(float)
    return out


def generate_signals(df, rsi_n, trend_n, rsi_buy, rsi_sell, hold_max):
    close = df["close"]
    ind = indicators(df, rsi_n, trend_n, rsi_buy, rsi_sell, hold_max)
    rsi = ind["rsi"]
    trend_ok = close > ind["sma_trend"]
    prior_high5 = ind["prior_high5"]

    raw_entry = (rsi < rsi_buy) & trend_ok

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_prior_high5 = np.nan

    rsi_vals = rsi.to_numpy()
    close_vals = close.to_numpy()
    prior_high5_vals = prior_high5.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_trade = 0
                entry_prior_high5 = prior_high5_vals[i]
        else:
            bars_in_trade += 1
            rsi_exit = (not np.isnan(rsi_vals[i])) and rsi_vals[i] > rsi_sell
            breakout_exit = (not np.isnan(entry_prior_high5)) and close_vals[i] > entry_prior_high5
            time_exit = bars_in_trade >= hold_max
            if rsi_exit or breakout_exit or time_exit:
                exits.iat[i] = True
                in_position = False
                bars_in_trade = 0
                entry_prior_high5 = np.nan

    return entries, exits