import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (60, 240, "int"),
    "n_slope": (10, 60, "int"),
    "n_pull": (10, 40, "int"),
    "rsi_entry": (30.0, 50.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, n_trend, n_slope, n_pull, rsi_entry, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()
    sma_trend_prev = sma_trend.shift(n_slope)
    trend_slope = sma_trend - sma_trend_prev

    sma_pull = close.rolling(n_pull, min_periods=n_pull).mean()
    rsi14 = _rsi(close, 14)

    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range
    close_position = close_position.fillna(0.5)

    regime_ok = (close > sma_trend) & (trend_slope > 0.0)
    pullback_ok = (close <= sma_pull) | (rsi14 < rsi_entry)
    rejection_ok = close_position > 0.5

    resolved = (close > sma_pull) & (rsi14 > 55.0)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["trend_slope"] = trend_slope
    out["sma_pull"] = sma_pull
    out["rsi14"] = rsi14
    out["close_position"] = close_position
    out["regime_ok"] = regime_ok
    out["pullback_ok"] = pullback_ok
    out["rejection_ok"] = rejection_ok
    out["resolved"] = resolved
    return out


def generate_signals(df, n_trend, n_slope, n_pull, rsi_entry, hold_max):
    ind = indicators(df, n_trend, n_slope, n_pull, rsi_entry, hold_max)
    close = df["close"]

    entries_raw = (
        ind["regime_ok"].fillna(False)
        & ind["pullback_ok"].fillna(False)
        & ind["rejection_ok"].fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    stop_frac = 0.03
    in_position = False
    bars_in_trade = 0
    sma_trend = ind["sma_trend"].values
    sma_pull = ind["sma_pull"].values
    rsi14 = ind["rsi14"].values
    entry_ok = entries_raw.values
    close_vals = close.values

    for i in range(n):
        if not in_position:
            if entry_ok[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            resolved = (close_vals[i] > sma_pull[i]) and (rsi14[i] > 55.0)
            time_stop = bars_in_trade >= hold_max
            regime_break = (
                not np.isnan(sma_trend[i])
                and close_vals[i] < sma_trend[i] * (1.0 - stop_frac)
            )
            if resolved or time_stop or regime_break:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits