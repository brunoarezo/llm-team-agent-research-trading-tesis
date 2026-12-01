import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_fast": (4, 20, "int"),
    "vol_slow": (40, 260, "int"),
    "ratio_umbral": (1.2, 3.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_fast, vol_slow, ratio_umbral, hold_max):
    close = df["close"]
    open_ = df["open"]

    log_ret = np.log(close / close.shift(1))

    rv_fast = log_ret.rolling(vol_fast).std()
    rv_slow = log_ret.rolling(vol_slow).std()

    ratio = rv_fast / rv_slow

    bearish_bar = close < open_

    # mínimo de cierres de las últimas vol_fast barras (incluye la barra actual)
    rolling_min_close = close.rolling(vol_fast).min()
    is_min_close = close <= rolling_min_close

    out = pd.DataFrame(index=df.index)
    out["rv_fast"] = rv_fast
    out["rv_slow"] = rv_slow
    out["ratio"] = ratio
    out["bearish_bar"] = bearish_bar.astype(float)
    out["is_min_close"] = is_min_close.astype(float)

    return out


def generate_signals(df, vol_fast, vol_slow, ratio_umbral, hold_max):
    close = df["close"]
    open_ = df["open"]

    log_ret = np.log(close / close.shift(1))

    rv_fast = log_ret.rolling(vol_fast).std()
    rv_slow = log_ret.rolling(vol_slow).std()

    bearish_bar = close < open_
    rolling_min_close = close.rolling(vol_fast).min()
    is_min_close = close <= rolling_min_close

    shock_condition = (rv_fast > ratio_umbral * rv_slow) & bearish_bar & is_min_close
    shock_condition = shock_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_idx = -1
    # máximo de cierres de las vol_fast barras previas a la entrada
    prior_max_close = close.shift(1).rolling(vol_fast).max()

    rv_fast_vals = rv_fast.values
    rv_slow_vals = rv_slow.values
    shock_vals = shock_condition.values
    close_vals = close.values
    prior_max_vals = prior_max_close.values

    for i in range(n):
        if not in_position:
            if shock_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_idx = i
        else:
            bars_in_pos += 1
            rf = rv_fast_vals[i]
            rs = rv_slow_vals[i]
            normalized = (
                not np.isnan(rf) and not np.isnan(rs) and rf < rs
            )
            target_max = prior_max_vals[entry_idx]
            recovered = (
                not np.isnan(target_max) and close_vals[i] > target_max
            )
            timed_out = bars_in_pos >= hold_max

            if normalized or recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits