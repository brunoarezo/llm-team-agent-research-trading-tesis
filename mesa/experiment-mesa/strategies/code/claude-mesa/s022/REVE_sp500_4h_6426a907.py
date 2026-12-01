import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "w": (4, 12, "int"),
    "d_min": (3, 7, "int"),
}

FIXED_SIGMA_WINDOW = 120
MAG_K = 0.5
HOLD_MIN = 4
HOLD_MAX = 10


def _operable_mask(df):
    idx = df.index
    if hasattr(idx, "hour"):
        hours = idx.hour
    else:
        hours = pd.to_datetime(idx).hour
    return hours != 0


def indicators(df, w, d_min):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    sigma_fija = log_ret.rolling(FIXED_SIGMA_WINDOW).std().shift(1)

    operable = _operable_mask(df)

    # Previous operable close: for each bar, the close of the previous operable bar.
    prev_operable_close = close.where(operable).ffill().shift(1)

    down_close = (close < prev_operable_close).astype(float)
    down_close = down_close.where(operable, np.nan)

    up_close = (close > prev_operable_close).astype(float)
    up_close = up_close.where(operable, np.nan)

    # D: count of last w operable bars with down close, computed over operable-only series
    down_only = down_close[operable]
    D_op = down_only.rolling(w, min_periods=w).sum()
    D = pd.Series(np.nan, index=df.index)
    D.loc[down_only.index] = D_op.values

    u_window = int(math.ceil(w / 2))
    up_only = up_close[operable]
    U_op = up_only.rolling(u_window, min_periods=u_window).sum()
    U = pd.Series(np.nan, index=df.index)
    U.loc[up_only.index] = U_op.values

    # Magnitude: (close[w] - close)/close over w bars back, i.e. past w bars drop
    close_w_ago = close.shift(w)
    magnitude = (close_w_ago - close) / close
    threshold = MAG_K * sigma_fija * math.sqrt(w)

    out = pd.DataFrame(index=df.index)
    out["sigma_fija"] = sigma_fija
    out["D"] = D
    out["U"] = U
    out["magnitude"] = magnitude
    out["mag_threshold"] = threshold
    out["operable"] = operable
    return out


def generate_signals(df, w, d_min):
    ind = indicators(df, w, d_min)
    close = df["close"]
    operable = ind["operable"].astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    if d_min > w:
        return (
            pd.Series(entries, index=df.index),
            pd.Series(exits, index=df.index),
        )

    D = ind["D"].values
    U = ind["U"].values
    magnitude = ind["magnitude"].values
    mag_threshold = ind["mag_threshold"].values
    op = operable.values

    u_min = int(math.ceil(d_min / 2))
    hold_bars = int(min(max(w, HOLD_MIN), HOLD_MAX))

    in_position = False
    entry_pos = -1
    bars_held_operable = 0

    for i in range(n):
        if not op[i]:
            continue

        if in_position:
            bars_held_operable += 1
            cond_u = (not np.isnan(U[i])) and (U[i] >= u_min)
            cond_time = bars_held_operable >= hold_bars
            if cond_u or cond_time:
                exits[i] = True
                in_position = False
                entry_pos = -1
                bars_held_operable = 0
            continue

        if not in_position:
            cond_d = (not np.isnan(D[i])) and (D[i] >= d_min)
            cond_mag = (
                not np.isnan(magnitude[i])
                and not np.isnan(mag_threshold[i])
                and magnitude[i] >= mag_threshold[i]
            )
            if cond_d and cond_mag:
                entries[i] = True
                in_position = True
                entry_pos = i
                bars_held_operable = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s