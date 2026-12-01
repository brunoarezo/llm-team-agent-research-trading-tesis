import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w": (5, 16, "int"),
    "ov_min": (0.20, 0.55, "float"),
}

_OPERABLE_HOURS = (12, 16, 20)
_ATR_PERIOD = 20
_HOLD_BARS = 13
_STOP_MULT = 2.0
_TARGET_MULT = 1.5
_MAG_MULT = 1.25


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _atr20(df):
    tr = _true_range(df)
    return tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()


def _overlap_series(df):
    high = df["high"]
    low = df["low"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    inter_high = np.minimum(high.values, prev_high.values)
    inter_low = np.maximum(low.values, prev_low.values)
    numerator = np.clip(inter_high - inter_low, a_min=0.0, a_max=None)

    union_high = np.maximum(high.values, prev_high.values)
    union_low = np.minimum(low.values, prev_low.values)
    denom = union_high - union_low

    ov = np.where(denom > 0, numerator / denom, 0.0)
    ov_series = pd.Series(ov, index=df.index, dtype=float)
    ov_series.iloc[0] = np.nan  # no barra previa: textura indefinida
    return ov_series


def _next_operable_after(index):
    """Para cada posicion i, el indice de la primera barra operable
    estrictamente posterior a i (12:00/16:00/20:00 del broker). -1 si no hay."""
    n = len(index)
    is_operable = np.array([ts.hour in _OPERABLE_HOURS for ts in index])
    nxt = np.full(n, -1, dtype=np.int64)
    last_operable = -1
    for i in range(n - 1, -1, -1):
        nxt[i] = last_operable
        if is_operable[i]:
            last_operable = i
    return nxt


def indicators(df, w, ov_min):
    atr = _atr20(df)
    close = df["close"]

    close_ref = close.shift(w)
    atr_frozen_mag = atr.shift(w)  # ATR20 calculado hasta la barra anterior a la ventana
    mag_surplus = close - (close_ref + _MAG_MULT * atr_frozen_mag)

    ov = _overlap_series(df)
    ov_mean = ov.rolling(max(w - 1, 1), min_periods=max(w - 1, 1)).mean()

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr
    out["close_ref_w"] = close_ref
    out["atr_frozen_mag"] = atr_frozen_mag
    out["mag_surplus"] = mag_surplus
    out["overlap_pairwise"] = ov
    out["overlap_mean_window"] = ov_mean
    out["ov_min_threshold"] = ov_min
    return out


def generate_signals(df, w, ov_min):
    n = len(df)
    index = df.index

    atr = _atr20(df).values
    close_arr = df["close"].values
    open_arr = df["open"].values

    close_ref = df["close"].shift(w).values
    atr_frozen_mag = pd.Series(atr, index=index).shift(w).values

    mag_surplus = close_arr - (close_ref + _MAG_MULT * atr_frozen_mag)
    mag_cond = np.where(np.isnan(mag_surplus), False, mag_surplus >= 0.0)

    ov = _overlap_series(df)
    ov_mean = ov.rolling(max(w - 1, 1), min_periods=max(w - 1, 1)).mean().values
    tex_cond = np.where(np.isnan(ov_mean), False, ov_mean >= ov_min)

    raw_entry = mag_cond & tex_cond

    next_op = _next_operable_after(index)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    state = 0  # 0 flat, 1 pending_entry, 2 in_position, 3 pending_exit
    entry_idx = -1
    entry_price = 0.0
    entry_atr = np.nan
    pending_exec = -1

    for i in range(n):
        if state == 1:
            if i == pending_exec:
                entry_idx = i
                entry_price = open_arr[i]
                entry_atr = atr[i - 1] if i - 1 >= 0 else np.nan
                state = 2
        elif state == 3:
            if i == pending_exec:
                state = 0

        if state == 0:
            if raw_entry[i]:
                exec_idx = next_op[i]
                if exec_idx != -1:
                    entries_out[exec_idx - 1] = True
                    pending_exec = exec_idx
                    state = 1
        elif state == 2:
            held = i - entry_idx
            cond_time = held >= _HOLD_BARS
            if not np.isnan(entry_atr):
                cond_stop = close_arr[i] <= entry_price - _STOP_MULT * entry_atr
                cond_target = close_arr[i] >= entry_price + _TARGET_MULT * entry_atr
            else:
                cond_stop = False
                cond_target = False

            if cond_time or cond_stop or cond_target:
                exec_idx = next_op[i]
                if exec_idx != -1:
                    exits_out[exec_idx - 1] = True
                    pending_exec = exec_idx
                    state = 3
                else:
                    exits_out[i] = True
                    state = 0

    entries = pd.Series(entries_out, index=index)
    exits = pd.Series(exits_out, index=index)
    return entries, exits