import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_len": (40, 120, "int"),
    "disloc_atr": (2.0, 6.0, "float"),
    "vol_mult": (0.8, 2.0, "float"),
    "rebound_atr": (1.5, 5.0, "float"),
    "hold_cap": (8, 40, "int"),
}

_ATR_LEN = 20
_ANCHOR_SHIFT = 20
_VOL_WINDOW = 50
_STOP_ATR = 2.0


def _active_mask(df):
    return df.index.hour != 0


def _compute_core(df, anchor_len, disloc_atr, vol_mult):
    """Computes all continuous series on the 'active' (hour != 00:00) subseries."""
    mask = _active_mask(df)
    sub_idx = df.index[mask]

    close = df["close"].reindex(sub_idx)
    high = df["high"].reindex(sub_idx)
    low = df["low"].reindex(sub_idx)
    volume = df["volume"].reindex(sub_idx)

    sma = close.rolling(anchor_len, min_periods=anchor_len).mean()
    sma_prev_anchor = sma.shift(_ANCHOR_SHIFT)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_LEN, min_periods=_ATR_LEN).mean()
    atr_prev = atr.shift(1)

    vol_median = volume.rolling(_VOL_WINDOW, min_periods=_VOL_WINDOW).median()

    threshold = sma - disloc_atr * atr_prev
    residual = close - sma
    trend_up = sma > sma_prev_anchor
    vol_ok = volume >= vol_mult * vol_median
    entry_cond = (close <= threshold) & trend_up & vol_ok

    return {
        "sub_idx": sub_idx,
        "close": close,
        "sma": sma,
        "sma_prev_anchor": sma_prev_anchor,
        "atr": atr,
        "atr_prev": atr_prev,
        "vol_median": vol_median,
        "threshold": threshold,
        "residual": residual,
        "trend_up": trend_up,
        "vol_ok": vol_ok,
        "entry_cond": entry_cond,
    }


def indicators(df, anchor_len, disloc_atr, vol_mult, rebound_atr, hold_cap):
    core = _compute_core(df, anchor_len, disloc_atr, vol_mult)
    sub_idx = core["sub_idx"]

    out = pd.DataFrame(index=df.index)
    out["sma_anchor"] = np.nan
    out["sma_anchor_prev"] = np.nan
    out["atr20"] = np.nan
    out["atr20_prev"] = np.nan
    out["vol_median50"] = np.nan
    out["entry_threshold"] = np.nan
    out["residual"] = np.nan
    out["trend_up"] = np.nan
    out["vol_ok"] = np.nan
    out["entry_cond_raw"] = np.nan

    out.loc[sub_idx, "sma_anchor"] = core["sma"].values
    out.loc[sub_idx, "sma_anchor_prev"] = core["sma_prev_anchor"].values
    out.loc[sub_idx, "atr20"] = core["atr"].values
    out.loc[sub_idx, "atr20_prev"] = core["atr_prev"].values
    out.loc[sub_idx, "vol_median50"] = core["vol_median"].values
    out.loc[sub_idx, "entry_threshold"] = core["threshold"].values
    out.loc[sub_idx, "residual"] = core["residual"].values
    out.loc[sub_idx, "trend_up"] = core["trend_up"].astype(float).values
    out.loc[sub_idx, "vol_ok"] = core["vol_ok"].astype(float).values
    out.loc[sub_idx, "entry_cond_raw"] = core["entry_cond"].astype(float).values

    return out


def generate_signals(df, anchor_len, disloc_atr, vol_mult, rebound_atr, hold_cap):
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    core = _compute_core(df, anchor_len, disloc_atr, vol_mult)
    sub_idx = core["sub_idx"]

    if len(sub_idx) == 0:
        return entries, exits

    close = core["close"]
    atr_prev = core["atr_prev"]
    entry_cond = core["entry_cond"]

    position_open = False
    entry_close = None
    locked_atr = None
    bars_held = 0

    for t in sub_idx:
        if not position_open:
            cond = entry_cond.loc[t]
            a_val = atr_prev.loc[t]
            if bool(cond) and pd.notna(a_val) and a_val > 0:
                entries.loc[t] = True
                position_open = True
                entry_close = close.loc[t]
                locked_atr = a_val
                bars_held = 0
        else:
            bars_held += 1
            c = close.loc[t]
            exit_now = False
            if c >= entry_close + rebound_atr * locked_atr:
                exit_now = True
            elif c <= entry_close - _STOP_ATR * locked_atr:
                exit_now = True
            if bars_held >= hold_cap:
                exit_now = True
            if exit_now:
                exits.loc[t] = True
                position_open = False
                entry_close = None
                locked_atr = None
                bars_held = 0

    return entries, exits