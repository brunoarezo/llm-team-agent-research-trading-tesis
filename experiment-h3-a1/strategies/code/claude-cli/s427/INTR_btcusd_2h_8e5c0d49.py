import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (2, 8, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "hold_bars": (2, 10, "int"),
    "atr_window": (10, 50, "int"),
}


def indicators(df, lookback_bars, drop_atr, hold_bars, atr_window):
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
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    cum_return = close / close.shift(lookback_bars) - 1.0
    atr_frac = atr / close

    is_funding_bar = df.index.hour.isin([0, 8, 16])

    rolling_high_prev = high.shift(1).rolling(lookback_bars, min_periods=lookback_bars).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_frac"] = atr_frac
    out["cum_return"] = cum_return
    out["drop_threshold"] = -drop_atr * atr_frac
    out["is_funding_bar"] = is_funding_bar.astype(float)
    out["rolling_high_prev"] = rolling_high_prev

    return out


def generate_signals(df, lookback_bars, drop_atr, hold_bars, atr_window):
    ind = indicators(df, lookback_bars, drop_atr, hold_bars, atr_window)

    close = df["close"]

    entry_condition = (
        (ind["is_funding_bar"] > 0.5)
        & (ind["cum_return"] < ind["drop_threshold"])
        & ind["cum_return"].notna()
        & ind["drop_threshold"].notna()
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    rolling_high_prev_arr = ind["rolling_high_prev"].to_numpy()
    close_arr = close.to_numpy()

    for pos in entry_positions:
        target_pos = pos + hold_bars
        if target_pos >= n:
            target_pos = n - 1

        barrier = rolling_high_prev_arr[pos]
        exit_pos = target_pos

        if not np.isnan(barrier):
            for j in range(pos + 1, target_pos + 1):
                if close_arr[j] >= barrier:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits