import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "ma_n": (10, 60, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_down, ma_n, k_atr, vol_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma_n_i = int(ma_n)
    vol_n_i = int(vol_n)
    n_down_i = int(n_down)

    ma = close.rolling(ma_n_i, min_periods=ma_n_i).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    lower_band = ma - k_atr * atr14

    down_close = close < prev_close
    consec_down = down_close.groupby(
        (~down_close).cumsum()
    ).cumcount() + 1
    consec_down = consec_down.where(down_close, 0)

    vol_avg = volume.rolling(vol_n_i, min_periods=vol_n_i).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr14"] = atr14
    out["lower_band"] = lower_band
    out["consec_down"] = consec_down
    out["vol_avg"] = vol_avg
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, n_down, ma_n, k_atr, vol_n, hold_max):
    ind = indicators(df, n_down, ma_n, k_atr, vol_n, hold_max)

    n_down_i = int(n_down)
    hold_max_i = int(hold_max)

    cond_down_seq = ind["consec_down"] >= n_down_i
    cond_below_band = ind["close"] < ind["lower_band"]
    cond_vol_contraction = ind["volume"] < ind["vol_avg"]

    raw_signal = (
        cond_down_seq & cond_below_band & cond_vol_contraction
    ).fillna(False)

    entries = raw_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = ind["ma"].index.to_series()
    ma_vals = ind["ma"].to_numpy()
    close_vals = ind["close"].to_numpy()
    entries_vals = entries.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            above_ma = (
                not np.isnan(ma_vals[i])
                and close_vals[i] > ma_vals[i]
            )
            if above_ma or bars_held >= hold_max_i:
                exits_vals[i] = True
                in_position = False

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_vals, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits