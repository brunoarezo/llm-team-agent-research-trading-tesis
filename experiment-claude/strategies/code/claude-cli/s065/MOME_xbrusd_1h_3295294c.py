import pandas as pd
import numpy as np

PARAM_SPACE = {
    "M": (3, 15, "int"),
    "imp_atr": (0.5, 3.0, "float"),
    "pull_frac": (0.1, 0.6, "float"),
    "hold": (3, 30, "int"),
    "ext_atr": (0.1, 1.0, "float"),
}


def indicators(df, M, imp_atr, pull_frac, hold, ext_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    close_lag_m = close.shift(M)
    impulse_ret = close / close_lag_m - 1.0
    impulse_thresh = imp_atr * atr / close

    hh = high.rolling(M, min_periods=M).max()
    ll = low.rolling(M, min_periods=M).min()

    impulse_amp = hh - ll
    pullback = hh - close
    pullback_ratio = pullback / impulse_amp.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["impulse_ret"] = impulse_ret
    out["impulse_thresh"] = impulse_thresh
    out["hh"] = hh
    out["ll"] = ll
    out["impulse_amp"] = impulse_amp
    out["pullback_ratio"] = pullback_ratio
    out["ext_level"] = hh + ext_atr * atr
    return out


def generate_signals(df, M, imp_atr, pull_frac, hold, ext_atr):
    close = df["close"]
    ind = indicators(df, M, imp_atr, pull_frac, hold, ext_atr)

    impulse_ok = ind["impulse_ret"] > ind["impulse_thresh"]
    shallow_pullback = ind["pullback_ratio"] < pull_frac

    confirm = (close > close.shift(1)) | (close > (ind["hh"] + ind["ll"]) / 2.0)

    valid = ind["impulse_amp"].notna() & ind["pullback_ratio"].notna() & ind["atr"].notna()

    entries = impulse_ok & shallow_pullback & confirm & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    ll_arr = ind["ll"].values
    ext_arr = ind["ext_level"].values
    close_arr = close.values

    for i in entry_idx:
        stop_level = ll_arr[i]
        target_level = ext_arr[i]
        max_j = min(i + hold, n - 1)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            c = close_arr[j]
            if np.isnan(stop_level) or np.isnan(target_level):
                continue
            if c > target_level or c < stop_level:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits