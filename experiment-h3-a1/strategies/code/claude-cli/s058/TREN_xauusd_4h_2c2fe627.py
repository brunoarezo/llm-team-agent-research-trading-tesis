import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (25, 80, "int"),
    "slope_lookback": (3, 15, "int"),
    "atr_period": (7, 25, "int"),
    "k_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_fast, n_slow, slope_lookback, atr_period, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()
    ma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()

    slope_slow = ma_slow - ma_slow.shift(slope_lookback)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    cross_up = (ma_fast > ma_slow) & (ma_fast.shift(1) <= ma_slow.shift(1))
    cross_down = (ma_fast < ma_slow) & (ma_fast.shift(1) >= ma_slow.shift(1))

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["slope_slow"] = slope_slow
    out["atr"] = atr
    out["cross_up"] = cross_up
    out["cross_down"] = cross_down
    out["trail_stop_level"] = close - k_atr * atr
    return out


def generate_signals(df, n_fast, n_slow, slope_lookback, atr_period, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, n_fast, n_slow, slope_lookback, atr_period, k_atr)
    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    atr = ind["atr"]
    cross_up = ind["cross_up"]
    cross_down = ind["cross_down"]

    entries_raw = (
        cross_up
        & (ind["slope_slow"] > 0)
        & (close > ma_fast)
        & (close > ma_slow)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = np.nan

    valid_cols = ma_fast.notna() & ma_slow.notna() & atr.notna()

    for i in range(n):
        if not valid_cols.iloc[i]:
            continue

        price_high = high.iloc[i]
        price_close = close.iloc[i]

        if in_position:
            if price_high > highest_since_entry or np.isnan(highest_since_entry):
                highest_since_entry = price_high if np.isnan(highest_since_entry) else max(highest_since_entry, price_high)

            trail_stop = highest_since_entry - k_atr * atr.iloc[i]

            exit_trail = price_close < trail_stop
            exit_cross = bool(cross_down.iloc[i])

            if exit_trail or exit_cross:
                exits.iloc[i] = True
                in_position = False
                highest_since_entry = np.nan
                continue

        if (not in_position) and bool(entries_raw.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            highest_since_entry = price_high

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits