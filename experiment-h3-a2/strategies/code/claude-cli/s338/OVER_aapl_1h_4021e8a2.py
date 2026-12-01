import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos_min": (0.4, 0.9, "float"),
    "rango_max": (1.2, 4.0, "float"),
    "n_vol": (5, 60, "int"),
}


def indicators(df, close_pos_min, rango_max, n_vol):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    median_tr = true_range.rolling(window=n_vol, min_periods=n_vol).median()
    tr_ratio = true_range / median_tr

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["true_range"] = true_range
    out["median_tr"] = median_tr
    out["tr_ratio"] = tr_ratio
    return out


def generate_signals(df, close_pos_min, rango_max, n_vol):
    ind = indicators(df, close_pos_min, rango_max, n_vol)

    idx = df.index
    session_date = pd.Series(idx.date, index=idx)
    is_last_bar = session_date != session_date.shift(-1)
    is_first_bar = session_date != session_date.shift(1)

    close_pos_ok = ind["close_pos"] >= close_pos_min
    range_ok = ind["tr_ratio"] <= rango_max

    valid = ind["close_pos"].notna() & ind["tr_ratio"].notna()

    entries = is_last_bar & close_pos_ok & range_ok & valid
    entries = entries.fillna(False)

    exits = is_first_bar.fillna(False)
    exits = exits & (~is_last_bar)

    entries = pd.Series(entries, index=df.index).fillna(False).astype(bool)
    exits = pd.Series(exits, index=df.index).fillna(False).astype(bool)

    return entries, exits