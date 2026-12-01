import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_vol": (1.3, 3.0, "float"),
    "n_vol": (10, 40, "int"),
    "n_atr": (10, 40, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, mult_vol, n_vol, n_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    vol_avg = volume.rolling(n_vol).mean()
    vol_spike = volume > (mult_vol * vol_avg)

    atr_ref = true_range.rolling(n_atr).mean().shift(1)

    range_shrinking = (rng < rng.shift(1)) & (rng.shift(1) < rng.shift(2))

    range_mean3 = rng.rolling(3).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["range"] = rng
    out["vol_avg"] = vol_avg
    out["vol_spike"] = vol_spike.astype(float)
    out["atr_ref"] = atr_ref
    out["range_shrinking"] = range_shrinking.astype(float)
    out["range_mean3"] = range_mean3
    return out


def generate_signals(df, mult_vol, n_vol, n_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    vol_avg = volume.rolling(n_vol).mean()
    vol_spike = volume > (mult_vol * vol_avg)
    vol_spike_t2 = vol_spike.shift(2)

    atr_ref = true_range.rolling(n_atr).mean().shift(1)

    range_shrinking = (rng < rng.shift(1)) & (rng.shift(1) < rng.shift(2))

    range_mean3 = rng.rolling(3).mean()
    range_contracted = range_mean3 < atr_ref

    entries = (
        vol_spike_t2.fillna(False)
        & range_shrinking.fillna(False)
        & range_contracted.fillna(False)
    )

    reexpansion = true_range > atr_ref
    reexpansion = reexpansion.fillna(False)

    entries_idx = np.where(entries.to_numpy())[0]
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_pos = -1
    reexp_arr = reexpansion.to_numpy()

    entry_positions = set(entries_idx.tolist())

    for pos in range(n):
        if not in_position:
            if pos in entry_positions:
                in_position = True
                entry_pos = pos
        else:
            bars_held = pos - entry_pos
            if reexp_arr[pos] or bars_held >= hold_bars:
                exits.iloc[pos] = True
                in_position = False

    return entries, exits