import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (20, 80, "int"),
    "vol_pct": (75.0, 97.0, "float"),
    "rng_mult": (1.0, 2.5, "float"),
    "abs_thr": (0.5, 0.8, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, vol_win, vol_pct, rng_mult, abs_thr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

    # Percentil rodante del volumen (percentil de la barra actual respecto a
    # su propia ventana histórica reciente, sin mirar al futuro).
    vol_rank_pct = (
        volume.rolling(vol_win, min_periods=vol_win)
        .apply(lambda x: (x <= x[-1]).mean() * 100.0, raw=True)
    )

    rng_mean = rng.rolling(vol_win, min_periods=vol_win).mean()

    close_pos = (close - low) / (high - low)
    close_pos = close_pos.replace([np.inf, -np.inf], np.nan)

    bearish_bar = close < close.shift(1)

    out = pd.DataFrame(
        {
            "range": rng,
            "range_mean": rng_mean,
            "vol_rank_pct": vol_rank_pct,
            "close_pos": close_pos,
            "bearish_bar": bearish_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_win, vol_pct, rng_mult, abs_thr, hold_bars):
    high = df["high"]
    close = df["close"]

    ind = indicators(df, vol_win, vol_pct, rng_mult, abs_thr, hold_bars)

    capitulation_vol = ind["vol_rank_pct"] > vol_pct
    wide_range = ind["range"] > (rng_mult * ind["range_mean"])
    bearish_bar = ind["bearish_bar"] > 0.5
    absorbed_close = ind["close_pos"] > abs_thr

    entries = capitulation_vol & wide_range & bearish_bar & absorbed_close
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_high = high_arr[i]
        limit = min(i + hold_bars, n - 1)
        exit_pos = None
        for j in range(i + 1, limit + 1):
            if close_arr[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        if exit_pos > i:
            exits.iloc[exit_pos] = True

    return entries, exits