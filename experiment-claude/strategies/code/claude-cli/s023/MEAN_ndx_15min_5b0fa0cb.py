import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "d_mult": (0.2, 1.8, "float"),
    "p_mult": (0.5, 2.5, "float"),
    "vol_lookback": (10, 30, "int"),
    "min_bars_since_open": (1, 5, "int"),
    "max_bars_since_open": (5, 13, "int"),
}


def indicators(df, d_mult, p_mult, vol_lookback, min_bars_since_open, max_bars_since_open):
    idx = df.index
    minutes = idx.hour * 60 + idx.minute
    session_start = 14 * 60 + 30   # 14:30 UTC
    session_end = 21 * 60          # 21:00 UTC
    in_session = (minutes >= session_start) & (minutes <= session_end)

    session_date = pd.Series(idx.date, index=idx)

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical_price * df["volume"]

    pv_masked = pv.where(in_session, 0.0)
    vol_masked = df["volume"].where(in_session, 0.0)

    cum_pv = pv_masked.groupby(session_date).cumsum()
    cum_vol = vol_masked.groupby(session_date).cumsum()

    vwap = cum_pv / cum_vol.replace(0, np.nan)
    vwap = vwap.where(in_session, np.nan)

    step = pd.Series(np.where(in_session, 1, 0), index=idx)
    bar_idx = step.groupby(session_date).cumsum() - 1.0
    bar_idx = bar_idx.where(in_session, np.nan)

    dist = df["close"] - vwap

    tmp = pd.DataFrame({"bar_idx_int": bar_idx.round(), "dist": dist})
    dist_std = pd.Series(np.nan, index=idx)
    min_p = max(5, vol_lookback // 2)
    for b, g in tmp.groupby("bar_idx_int"):
        if pd.isna(b):
            continue
        g_sorted = g.sort_index()
        shifted = g_sorted["dist"].shift(1)  # excluye la sesion actual
        std_vals = shifted.rolling(window=vol_lookback, min_periods=min_p).std()
        dist_std.loc[g_sorted.index] = std_vals.values

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    rng = (df["high"] - df["low"])
    upper_half = ((df["close"] - df["low"]) >= 0.5 * rng).astype(float)

    out = pd.DataFrame(
        {
            "vwap": vwap,
            "dist": dist,
            "dist_std": dist_std,
            "atr": atr,
            "bar_idx": bar_idx,
            "upper_half": upper_half,
            "minutes": pd.Series(minutes, index=idx).astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, d_mult, p_mult, vol_lookback, min_bars_since_open, max_bars_since_open):
    ind = indicators(df, d_mult, p_mult, vol_lookback, min_bars_since_open, max_bars_since_open)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    vwap = ind["vwap"].values
    dist = ind["dist"].values
    dist_std = ind["dist_std"].values
    bar_idx = ind["bar_idx"].values
    upper_half = ind["upper_half"].values
    atr = ind["atr"].values
    minutes = ind["minutes"].values

    lo_bars = min(min_bars_since_open, max_bars_since_open)
    hi_bars = max(min_bars_since_open, max_bars_since_open)
    session_end = 21 * 60

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            exit_now = False
            if not np.isnan(vwap[i]) and close[i] >= vwap[i]:
                exit_now = True
            if minutes[i] >= session_end:
                exit_now = True
            if (not np.isnan(entry_atr)) and close[i] <= entry_price - p_mult * entry_atr:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
            continue

        if np.isnan(vwap[i]) or np.isnan(dist_std[i]) or np.isnan(atr[i]) or np.isnan(bar_idx[i]):
            continue
        if bar_idx[i] < lo_bars or bar_idx[i] > hi_bars:
            continue

        cond_dist = dist[i] < -d_mult * dist_std[i]
        cond_shape = upper_half[i] >= 0.5

        if cond_dist and cond_shape:
            entries.iloc[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr[i]

    return entries, exits