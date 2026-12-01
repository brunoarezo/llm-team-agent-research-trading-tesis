import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_mult": (2.0, 6.0, "float"),
    "vol_mult": (1.0, 4.0, "float"),
    "target_atr": (1.5, 4.5, "float"),
    "hold_max": (6, 40, "int"),
}

_ATR_PERIOD = 20
_K_SET = [3, 6, 12, 18]
_VOL_WINDOW = 60
_STOP_ATR = 2.0


def _build_subseries(df):
    mask = df.index.hour != 0
    sub = df.loc[mask, ["high", "low", "close", "volume"]].copy()
    return sub


def _atr_causal(sub):
    high = sub["high"]
    low = sub["low"]
    close = sub["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()
    return atr


def indicators(df, drop_mult, vol_mult, target_atr, hold_max):
    sub = _build_subseries(df)
    close = sub["close"]
    volume = sub["volume"]

    atr = _atr_causal(sub)

    drop_ratios = []
    for k in _K_SET:
        delta = close - close.shift(k)
        atr_prev_k = atr.shift(k)
        ratio = delta / atr_prev_k
        drop_ratios.append(ratio)
    drop_ratio_min = pd.concat(drop_ratios, axis=1).min(axis=1)

    drop_cond = pd.concat(
        [r <= -drop_mult for r in drop_ratios], axis=1
    ).any(axis=1)

    vol_median_60 = volume.rolling(_VOL_WINDOW, min_periods=_VOL_WINDOW).median()
    vol_ratio = volume / vol_median_60
    vol_cond = vol_ratio >= vol_mult

    armed = (drop_cond & vol_cond).fillna(False)

    out = pd.DataFrame(
        {
            "atr": atr,
            "drop_ratio_min": drop_ratio_min,
            "vol_ratio": vol_ratio,
            "armed": armed.astype(float),
        },
        index=sub.index,
    )
    out = out.reindex(df.index)
    return out


def generate_signals(df, drop_mult, vol_mult, target_atr, hold_max):
    ind = indicators(df, drop_mult, vol_mult, target_atr, hold_max)

    sub_idx = ind.dropna(subset=["atr"]).index
    sub_idx = ind.loc[ind["armed"].notna()].index
    armed_sub = ind.loc[sub_idx, "armed"].fillna(0.0) >= 1.0
    close_sub = df.loc[sub_idx, "close"]
    atr_sub = ind.loc[sub_idx, "atr"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx_list = list(sub_idx)
    n = len(idx_list)

    in_position = False
    entry_price = None
    A = None
    bars_held = 0
    pending_entry = False

    for i in range(n):
        t = idx_list[i]

        if in_position:
            bars_held += 1
            c = close_sub.loc[t]
            exit_now = False
            if c >= entry_price + target_atr * A:
                exit_now = True
            elif c <= entry_price - _STOP_ATR * A:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            if exit_now:
                exits.loc[t] = True
                in_position = False
                entry_price = None
                A = None
                bars_held = 0
            continue

        confirmed = False
        if pending_entry:
            prev_t = idx_list[i - 1]
            if close_sub.loc[t] > close_sub.loc[prev_t]:
                entries.loc[t] = True
                in_position = True
                entry_price = close_sub.loc[t]
                A = atr_sub.loc[prev_t]
                bars_held = 0
                confirmed = True
            pending_entry = False

        if confirmed:
            continue

        if bool(armed_sub.loc[t]):
            pending_entry = True
        else:
            pending_entry = False

    return entries, exits