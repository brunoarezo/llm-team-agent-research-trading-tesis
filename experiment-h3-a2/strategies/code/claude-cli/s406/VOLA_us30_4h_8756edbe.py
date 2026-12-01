import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 40, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "ma_len": (20, 100, "int"),
    "hold_bars": (2, 15, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_len, exp_mult, ma_len, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_prev = atr.shift(1)

    expansion = tr > (exp_mult * atr_prev)
    ma = df["close"].rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["expansion"] = expansion.astype(float)
    out["ma"] = ma
    return out


def generate_signals(df, atr_len, exp_mult, ma_len, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_prev = atr.shift(1)

    expansion = tr > (exp_mult * atr_prev)
    ma = df["close"].rolling(ma_len, min_periods=ma_len).mean()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    expansion_vals = expansion.values
    tr_vals = tr.values
    close_vals = df["close"].values
    open_vals = df["open"].values
    ma_vals = ma.values
    atr_vals = atr.values
    atr_prev_vals = atr_prev.values

    in_position = False
    entry_idx = -1
    waiting_for_contraction = False
    exp_idx = -1
    exp_tr = np.nan
    exp_ma_ok = False

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False
            if not np.isnan(tr_vals[i]) and not np.isnan(atr_prev_vals[i]):
                if tr_vals[i] < atr_prev_vals[i]:
                    exit_now = True
            if bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                waiting_for_contraction = False
            continue

        if waiting_for_contraction:
            valid_tr = not np.isnan(tr_vals[i]) and not np.isnan(exp_tr)
            contraction_confirmed = valid_tr and (tr_vals[i] < exp_tr)
            buying_pressure = close_vals[i] > open_vals[i]
            if contraction_confirmed and buying_pressure:
                if exp_ma_ok:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                waiting_for_contraction = False
            else:
                if expansion_vals[i] == 1.0:
                    exp_idx = i
                    exp_tr = tr_vals[i]
                    exp_ma_ok = (not np.isnan(ma_vals[i])) and (close_vals[i] < ma_vals[i])
                    waiting_for_contraction = True
                else:
                    waiting_for_contraction = False
            continue

        if expansion_vals[i] == 1.0:
            exp_idx = i
            exp_tr = tr_vals[i]
            exp_ma_ok = (not np.isnan(ma_vals[i])) and (close_vals[i] < ma_vals[i])
            waiting_for_contraction = True

    return entries, exits