import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imp_atr": (2.0, 7.0, "float"),
    "trail_atr": (1.5, 5.5, "float"),
    "hold_max": (6, 40, "int"),
}

ATR_LEN = 20
SMA_LEN = 140
STOP_ATR = 1.5
K_SET = (4, 6, 9, 13)


def _true_range(high, low, close_prev):
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _wilder_atr(high, low, close, length):
    close_prev = close.shift(1)
    tr = _true_range(high, low, close_prev)
    atr = tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    return atr


def _subseries_mask(df):
    idx = df.index
    try:
        hours = idx.hour
    except AttributeError:
        hours = pd.to_datetime(idx).hour
    return hours != 0


def indicators(df, imp_atr, trail_atr, hold_max):
    mask = _subseries_mask(df)
    sub = df.loc[mask]

    close = sub["close"]
    high = sub["high"]
    low = sub["low"]

    atr = _wilder_atr(high, low, close, ATR_LEN)
    atr_prev = atr.shift(1)
    sma = close.rolling(SMA_LEN, min_periods=SMA_LEN).mean()

    impulse_max = pd.Series(-np.inf, index=sub.index)
    for k in K_SET:
        diff = close - close.shift(k)
        atr_prev_k = atr.shift(k)
        norm = diff / atr_prev_k.replace(0, np.nan)
        impulse_max = pd.concat([impulse_max, norm], axis=1).max(axis=1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr.reindex(df.index)
    out["atr_prev"] = atr_prev.reindex(df.index)
    out["sma"] = sma.reindex(df.index)
    out["impulse_max_norm"] = impulse_max.reindex(df.index)
    out["close_sub"] = close.reindex(df.index)
    out["is_sub"] = pd.Series(mask, index=df.index)

    return out


def generate_signals(df, imp_atr, trail_atr, hold_max):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    mask = _subseries_mask(df)
    sub_positions = np.flatnonzero(mask.to_numpy())

    if len(sub_positions) < max(K_SET) + SMA_LEN + 2:
        return entries, exits

    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()

    m = len(sub_positions)
    close_sub = close_arr[sub_positions]
    high_sub = high_arr[sub_positions]
    low_sub = low_arr[sub_positions]

    close_sub_s = pd.Series(close_sub)
    high_sub_s = pd.Series(high_sub)
    low_sub_s = pd.Series(low_sub)

    atr_sub = _wilder_atr(high_sub_s, low_sub_s, close_sub_s, ATR_LEN).to_numpy()
    sma_sub = close_sub_s.rolling(SMA_LEN, min_periods=SMA_LEN).mean().to_numpy()

    atr_prev_k = {}
    diff_k = {}
    for k in K_SET:
        atr_prev_k[k] = pd.Series(atr_sub).shift(k).to_numpy()
        diff_k[k] = close_sub - np.concatenate([np.full(k, np.nan), close_sub[:-k]]) if k < m else np.full(m, np.nan)

    long_cond = np.zeros(m, dtype=bool)
    for k in K_SET:
        with np.errstate(invalid="ignore", divide="ignore"):
            cond_k = diff_k[k] >= (imp_atr * atr_prev_k[k])
        cond_k = np.nan_to_num(cond_k, nan=False).astype(bool)
        long_cond |= cond_k

    trend_cond = close_sub > sma_sub
    trend_cond = np.nan_to_num(trend_cond, nan=False).astype(bool)

    entry_signal_sub = long_cond & trend_cond

    entries_sub = np.zeros(m, dtype=bool)
    exits_sub = np.zeros(m, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    A = np.nan
    M = np.nan
    bars_held = 0

    for i in range(m):
        if in_position:
            if i > entry_idx:
                M = max(M, close_sub[i])
                bars_held += 1

                cond_trail = close_sub[i] <= (M - trail_atr * A)
                cond_stop = close_sub[i] <= (entry_price - STOP_ATR * A)
                cond_hold = bars_held >= hold_max

                if cond_trail or cond_stop or cond_hold:
                    exits_sub[i] = True
                    in_position = False
                    entry_idx = -1
        else:
            if entry_signal_sub[i] and not np.isnan(atr_sub[i]):
                entries_sub[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_sub[i]
                A = atr_sub[i]
                M = close_sub[i]
                bars_held = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)
    entries_arr[sub_positions] = entries_sub
    exits_arr[sub_positions] = exits_sub

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits