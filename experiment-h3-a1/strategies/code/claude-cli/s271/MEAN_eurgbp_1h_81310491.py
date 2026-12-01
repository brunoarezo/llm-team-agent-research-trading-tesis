import pandas as pd
import numpy as np

PARAM_SPACE = {
    "wick_mult": (1.2, 4.0, "float"),
    "range_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "regime_n": (30, 150, "int"),
    "hold_max": (3, 24, "int"),
}


def indicators(df, wick_mult, range_n, atr_n, regime_n, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    body = (close - open_).abs()
    rng = high - low
    lower_wick = np.minimum(open_, close) - low

    body_safe = body.replace(0.0, np.nan)
    wick_to_body = lower_wick / body_safe

    avg_range = rng.rolling(range_n, min_periods=range_n).mean()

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
    atr_median = atr.rolling(regime_n, min_periods=regime_n).median()

    hour = df.index.hour
    london_session = pd.Series(
        (hour >= 7) & (hour < 16), index=df.index
    )

    out = pd.DataFrame(
        {
            "body": body,
            "range": rng,
            "lower_wick": lower_wick,
            "wick_to_body": wick_to_body,
            "avg_range": avg_range,
            "atr": atr,
            "atr_median": atr_median,
            "london_session": london_session.astype(float),
            "signal_high": high,
            "signal_low": low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, wick_mult, range_n, atr_n, regime_n, hold_max):
    ind = indicators(df, wick_mult, range_n, atr_n, regime_n, hold_max)

    wick_condition = ind["lower_wick"] > (wick_mult * ind["body"])
    displacement_condition = ind["range"] > ind["avg_range"]
    regime_condition = ind["atr"] < ind["atr_median"]
    session_condition = ind["london_session"] > 0.5

    valid_data = (
        ind["avg_range"].notna()
        & ind["atr"].notna()
        & ind["atr_median"].notna()
    )

    signal_bar = (
        wick_condition
        & displacement_condition
        & regime_condition
        & session_condition
        & valid_data
    )

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    entries_arr = entries.to_numpy()
    signal_high = ind["signal_high"].to_numpy()
    signal_low = ind["signal_low"].to_numpy()

    in_position = False
    entry_idx = -1
    target = np.nan
    invalid_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close[i] > target
            hit_invalid = close[i] < invalid_level
            timed_out = bars_held >= hold_max
            if hit_target or hit_invalid or timed_out:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            signal_bar_idx = i - 1
            if signal_bar_idx >= 0:
                target = signal_high[signal_bar_idx]
                invalid_level = signal_low[signal_bar_idx]
            else:
                target = close[i]
                invalid_level = close[i]

    return entries, exits