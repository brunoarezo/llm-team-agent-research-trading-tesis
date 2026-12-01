import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "vol_n": (10, 40, "int"),
    "k": (1.0, 4.0, "float"),
    "trend_n": (60, 200, "int"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, ma_n, vol_n, k, trend_n, hold_max):
    close = df["close"]

    ma_n_price = close.rolling(ma_n).mean()
    trend_n_price = close.rolling(trend_n).mean()

    log_ret = np.log(close / close.shift(1))
    sd_ret = log_ret.rolling(vol_n).std()

    band = ma_n_price - k * sd_ret * close

    ret_3 = close.pct_change(3)

    out = pd.DataFrame(index=df.index)
    out["ma_n_price"] = ma_n_price
    out["trend_n_price"] = trend_n_price
    out["sd_ret"] = sd_ret
    out["band"] = band
    out["ret_3"] = ret_3
    out["close"] = close
    return out


def generate_signals(df, ma_n, vol_n, k, trend_n, hold_max):
    ind = indicators(df, ma_n, vol_n, k, trend_n, hold_max)
    close = df["close"]

    ma_n_price = ind["ma_n_price"]
    trend_n_price = ind["trend_n_price"]
    band = ind["band"]
    ret_3 = ind["ret_3"]

    valid = ma_n_price.notna() & trend_n_price.notna() & band.notna() & ret_3.notna()

    long_condition = (
        (close < band)
        & (ret_3 < 0)
        & (close > trend_n_price)
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    ma_vals = ma_n_price.values
    trend_vals = trend_n_price.values
    cond_vals = long_condition.values

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_signal = False

            if not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]:
                exit_signal = True
            elif not np.isnan(trend_vals[i]) and close_vals[i] < trend_vals[i]:
                exit_signal = True
            elif bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits