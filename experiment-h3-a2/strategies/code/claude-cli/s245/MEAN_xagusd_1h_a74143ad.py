import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_n": (2, 10, "int"),
    "disloc_atr": (0.5, 3.0, "float"),
    "bb_n": (10, 40, "int"),
    "hora_salida": (8, 12, "int"),
}


def _hour_of(df):
    return pd.Series(df.index.hour, index=df.index)


def indicators(df, look_n, disloc_atr, bb_n, hora_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    ret_n = close / close.shift(look_n) - 1.0

    bb_mid = close.rolling(bb_n, min_periods=bb_n).mean()
    bb_std = close.rolling(bb_n, min_periods=bb_n).std(ddof=0)
    bb_lower = bb_mid - 2.0 * bb_std
    bb_upper = bb_mid + 2.0 * bb_std

    hour = _hour_of(df)
    asian_window = (hour >= 23) | (hour < 6)

    disloc_threshold = -disloc_atr * (atr14 / close)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ret_n"] = ret_n
    out["disloc_threshold"] = disloc_threshold
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_lower
    out["bb_upper"] = bb_upper
    out["asian_window"] = asian_window.astype(float)
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, look_n, disloc_atr, bb_n, hora_salida):
    close = df["close"]
    n = len(df)

    ind = indicators(df, look_n, disloc_atr, bb_n, hora_salida)

    valid = ind["atr14"].notna() & ind["ret_n"].notna() & ind["bb_lower"].notna()

    cond_asian = ind["asian_window"] > 0.5
    cond_disloc = ind["ret_n"] < ind["disloc_threshold"]
    cond_bb = close < ind["bb_lower"]

    entries = valid & cond_asian & cond_disloc & cond_bb
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    bb_mid_vals = ind["bb_mid"].to_numpy()
    hour_vals = ind["hour"].to_numpy()

    exit_positions = set()

    for start in entry_positions:
        exit_idx = None
        limit = min(start + 12, n - 1)
        for j in range(start + 1, limit + 1):
            if not np.isnan(bb_mid_vals[j]) and close_vals[j] > bb_mid_vals[j]:
                exit_idx = j
                break
            if not np.isnan(hour_vals[j]) and hour_vals[j] >= hora_salida:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = limit
        exit_positions.add(exit_idx)

    if exit_positions:
        exits.iloc[list(exit_positions)] = True

    return entries, exits