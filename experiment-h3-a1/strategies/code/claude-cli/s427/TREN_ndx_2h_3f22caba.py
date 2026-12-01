import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (80, 220, "int"),
    "pullback_ma": (5, 40, "int"),
    "depth_atr": (0.3, 2.0, "float"),
    "hold_bars": (4, 20, "int"),
    "stop_atr": (1.5, 3.5, "float"),
}


def _atr(df, period=14):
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
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, trend_ma, pullback_ma, depth_atr, hold_bars, stop_atr):
    close = df["close"]

    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()
    trend_slope = trend_sma - trend_sma.shift(10)

    pullback_sma = close.rolling(pullback_ma, min_periods=pullback_ma).mean()
    atr14 = _atr(df, 14)

    depth = (pullback_sma - close) / atr14

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["trend_slope"] = trend_slope
    out["pullback_sma"] = pullback_sma
    out["atr14"] = atr14
    out["depth_atr_value"] = depth
    return out


def generate_signals(df, trend_ma, pullback_ma, depth_atr, hold_bars, stop_atr):
    close = df["close"]

    ind = indicators(df, trend_ma, pullback_ma, depth_atr, hold_bars, stop_atr)

    trend_up = (close > ind["trend_sma"]) & (ind["trend_slope"] > 0)
    pulled_back = ind["depth_atr_value"] >= depth_atr

    setup = trend_up & pulled_back
    setup = setup.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    bars_in_trade = 0

    close_vals = close.values
    pullback_sma_vals = ind["pullback_sma"].values
    atr_vals = ind["atr14"].values
    setup_vals = setup.values

    for i in range(n):
        if not in_position:
            if setup_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            px = close_vals[i]
            psma = pullback_sma_vals[i]
            atr = atr_vals[i]

            recovered = (not np.isnan(psma)) and px > psma
            stop_hit = (
                (not np.isnan(atr))
                and atr > 0
                and px <= entry_price - stop_atr * atr
            )
            time_hit = bars_in_trade >= hold_bars

            if recovered or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                bars_in_trade = 0

    return entries, exits