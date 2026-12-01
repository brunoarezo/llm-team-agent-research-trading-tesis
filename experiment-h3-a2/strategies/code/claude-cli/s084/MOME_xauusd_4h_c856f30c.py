import pandas as pd
import numpy as np

PARAM_SPACE = {
    "thresh_atr": (0.2, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "range_pct": (0.5, 0.95, "float"),
    "lookback_n": (20, 120, "int"),
    "exit_ma": (5, 40, "int"),
}


def indicators(df, thresh_atr, atr_n, range_pct, lookback_n, exit_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    two_bar_return = close - close.shift(2)

    roll_high = high.shift(1).rolling(lookback_n, min_periods=lookback_n).max()
    roll_low = low.shift(1).rolling(lookback_n, min_periods=lookback_n).min()
    range_width = (roll_high - roll_low).replace(0, np.nan)
    range_position = (close - roll_low) / range_width

    exit_ma_series = close.rolling(exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "two_bar_return": two_bar_return,
            "two_bar_return_atr": two_bar_return / atr,
            "roll_high": roll_high,
            "roll_low": roll_low,
            "range_position": range_position,
            "exit_ma": exit_ma_series,
        },
        index=df.index,
    )
    return out


def generate_signals(df, thresh_atr, atr_n, range_pct, lookback_n, exit_ma):
    close = df["close"]
    ind = indicators(df, thresh_atr, atr_n, range_pct, lookback_n, exit_ma)

    two_consecutive_up = (close > close.shift(1)) & (close.shift(1) > close.shift(2))
    momentum_ok = ind["two_bar_return_atr"] > thresh_atr
    position_ok = ind["range_position"] > range_pct

    entries = two_consecutive_up & momentum_ok & position_ok
    entries = entries.fillna(False)

    exits_raw = close < ind["exit_ma"]
    exits = exits_raw.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits