import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anchor_len": (30, 70, "int"),
    "disloc_atr": (1.2, 3.0, "float"),
    "rebound_atr": (1.4, 3.0, "float"),
}

_ATR_LEN = 20
_SLOPE_LEN = 20
_STOP_ATR = 2.0
_HOLD_CAP = 24


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _active_mask(df):
    return df.index.hour != 0


def indicators(df, anchor_len, disloc_atr, rebound_atr):
    active = _active_mask(df)

    close_active = df["close"].where(active)
    sma_full = close_active.ffill().rolling(anchor_len, min_periods=anchor_len).mean()
    sma_anchor = sma_full.where(active)

    tr = _true_range(df)
    tr_active = tr.where(active)
    atr_full = tr_active.ffill().rolling(_ATR_LEN, min_periods=_ATR_LEN).mean()
    atr = atr_full.where(active)
    atr_prev = atr.shift(1)

    sma_slope_ref = sma_anchor.shift(_SLOPE_LEN)

    residual = df["close"] - sma_anchor
    residual_atr = residual / atr_prev

    out = pd.DataFrame(index=df.index)
    out["active"] = active
    out["sma_anchor"] = sma_anchor
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["sma_slope_ref"] = sma_slope_ref
    out["sma_rising"] = sma_anchor > sma_slope_ref
    out["residual_atr"] = residual_atr
    out["disloc_threshold"] = sma_anchor - disloc_atr * atr_prev
    out["dislocated"] = df["close"] <= out["disloc_threshold"]
    return out


def generate_signals(df, anchor_len, disloc_atr, rebound_atr):
    ind = indicators(df, anchor_len, disloc_atr, rebound_atr)
    active = ind["active"].to_numpy()
    close = df["close"].to_numpy()
    dislocated = ind["dislocated"].fillna(False).to_numpy()
    sma_rising = ind["sma_rising"].fillna(False).to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_close = np.nan
    entry_atr = np.nan
    bars_held = 0

    for t in range(n):
        if not active[t]:
            continue

        if in_position:
            bars_held += 1
            take_profit = close[t] >= entry_close + rebound_atr * entry_atr
            stop_loss = close[t] <= entry_close - _STOP_ATR * entry_atr
            time_stop = bars_held >= _HOLD_CAP

            if take_profit or stop_loss or time_stop:
                exits[t] = True
                in_position = False
                entry_close = np.nan
                entry_atr = np.nan
                bars_held = 0
            continue

        valid = (not np.isnan(atr_prev[t])) and dislocated[t] and sma_rising[t]
        if valid:
            entries[t] = True
            in_position = True
            entry_close = close[t]
            entry_atr = atr_prev[t]
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s