import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (6, 60, "int"),
    "ref_len": (120, 1200, "int"),
    "vol_q": (0.4, 0.95, "float"),
    "ma_len": (100, 800, "int"),
    "hold_bars": (6, 40, "int"),
}


def indicators(df, vol_len, ref_len, vol_q, ma_len, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(vol_len, min_periods=vol_len).std()
    rv_ref = rv.rolling(ref_len, min_periods=ref_len).median()
    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    quiet_tape = rv <= (vol_q * rv_ref)
    uptrend = close > sma

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_ref"] = rv_ref
    out["sma"] = sma
    out["quiet_tape"] = quiet_tape
    out["uptrend"] = uptrend
    return out


def generate_signals(df, vol_len, ref_len, vol_q, ma_len, hold_bars):
    ind = indicators(df, vol_len, ref_len, vol_q, ma_len, hold_bars)

    rv = ind["rv"]
    rv_ref = ind["rv_ref"]
    close = df["close"]
    sma = ind["sma"]

    valid = rv.notna() & rv_ref.notna() & sma.notna()

    quiet = rv <= (vol_q * rv_ref)
    uptrend = close > sma
    expand = rv > rv_ref
    downtrend = close < sma

    entry_signal = valid & quiet & uptrend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    entry_sig_arr = entry_signal.to_numpy()
    expand_arr = expand.to_numpy()
    downtrend_arr = downtrend.to_numpy()
    valid_arr = valid.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_sig_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cond_time = bars_held >= hold_bars
            cond_expand = valid_arr[i] and expand_arr[i]
            cond_downtrend = valid_arr[i] and downtrend_arr[i]
            if cond_time or cond_expand or cond_downtrend:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits