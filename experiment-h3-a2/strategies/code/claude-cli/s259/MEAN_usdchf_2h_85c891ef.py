import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (2, 6, "int"),
    "atr_n": (7, 30, "int"),
    "disp_mult": (0.5, 3.0, "float"),
    "vol_lookback": (100, 300, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_bars, atr_n, disp_mult, vol_lookback, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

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

    down_bar = close < close.shift(1)
    down_streak = down_bar.astype(int).groupby(
        (~down_bar).cumsum()
    ).cumsum()
    is_sequence = down_streak >= n_bars

    close_n_ago = close.shift(n_bars)
    displacement = close_n_ago - close
    displacement_atr = displacement / atr

    vol_sum_n = volume.rolling(n_bars, min_periods=n_bars).sum()
    vol_sum_median = vol_sum_n.rolling(
        vol_lookback, min_periods=vol_lookback
    ).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["down_streak"] = down_streak
    out["is_sequence"] = is_sequence.astype(float)
    out["displacement_atr"] = displacement_atr
    out["vol_sum_n"] = vol_sum_n
    out["vol_sum_median"] = vol_sum_median
    out["low_activity"] = (vol_sum_n < vol_sum_median).astype(float)
    out["reference_close"] = close_n_ago
    return out


def generate_signals(df, n_bars, atr_n, disp_mult, vol_lookback, hold_max):
    close = df["close"]
    ind = indicators(df, n_bars, atr_n, disp_mult, vol_lookback, hold_max)

    setup = (
        ind["is_sequence"].astype(bool)
        & (ind["displacement_atr"] > disp_mult)
        & ind["low_activity"].astype(bool)
        & ind["atr"].notna()
        & ind["vol_sum_median"].notna()
        & ind["reference_close"].notna()
    )

    entries = setup.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    target_close = np.nan

    close_vals = close.values
    entries_vals = entries.values
    ref_close_vals = ind["reference_close"].values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > target_close or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
                target_close = np.nan

        if not in_position and entries_vals[i]:
            in_position = True
            bars_held = 0
            target_close = ref_close_vals[i - 1] if i - 1 >= 0 else np.nan
            if np.isnan(target_close):
                in_position = False
                entries_vals[i] = False

    exits = pd.Series(exits_vals, index=df.index)
    entries = pd.Series(entries_vals, index=df.index)

    return entries, exits