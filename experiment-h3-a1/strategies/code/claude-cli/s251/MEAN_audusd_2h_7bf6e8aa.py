import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rsi": (5, 30, "int"),
    "n_trend": (20, 100, "int"),
    "rsi_in": (10.0, 40.0, "float"),
    "band": (0.0, 0.05, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_rsi, n_trend, rsi_in, band, hold_max):
    close = df["close"]

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.rolling(window=n_rsi, min_periods=n_rsi).mean()
    avg_loss = loss.rolling(window=n_rsi, min_periods=n_rsi).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain.values / avg_loss.values
    rsi_vals = 100.0 - (100.0 / (1.0 + rs))
    rsi = pd.Series(rsi_vals, index=df.index)

    trend_sma = close.rolling(window=n_trend, min_periods=n_trend).mean()
    lower_band = trend_sma * (1.0 - band)

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["trend_sma"] = trend_sma
    out["lower_band"] = lower_band
    return out


def generate_signals(df, n_rsi, n_trend, rsi_in, band, hold_max):
    ind = indicators(df, n_rsi, n_trend, rsi_in, band, hold_max)
    rsi = ind["rsi"]
    lower_band = ind["lower_band"]
    close = df["close"]

    rsi_out = 50.0

    raw_entry = (rsi <= rsi_in) & (close >= lower_band)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            r = rsi.iloc[i]
            exit_rsi = (not np.isnan(r)) and (r >= rsi_out)
            exit_hold = bars_in_trade >= hold_max
            if exit_rsi or exit_hold:
                exits.iloc[i] = True
                in_position = False

    return entries, exits