import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ret": (2, 12, "int"),
    "vent": (20, 200, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_ret, vent, k, hold_max):
    n_ret = int(n_ret)
    vent = int(vent)
    hold_max = int(hold_max)

    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    ret_a = log_close_a - log_close_a.shift(n_ret)
    ret_b = log_close_b - log_close_b.shift(n_ret)

    spread_ret = ret_a - ret_b
    std_spread = spread_ret.rolling(window=vent, min_periods=vent).std()

    vol_med_a = df_a["volume"].rolling(window=vent, min_periods=vent).median()
    vol_med_b = df_b["volume"].rolling(window=vent, min_periods=vent).median()

    a_illiquid = df_a["volume"] < vol_med_a
    b_illiquid = df_b["volume"] < vol_med_b

    upper = k * std_spread
    lower = -k * std_spread

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread_ret"] = spread_ret
    out["std_spread"] = std_spread
    out["upper_band"] = upper
    out["lower_band"] = lower
    out["vol_med_a"] = vol_med_a
    out["vol_med_b"] = vol_med_b
    out["a_illiquid"] = a_illiquid
    out["b_illiquid"] = b_illiquid

    return out


def generate_signals(df_a, df_b, n_ret, vent, k, hold_max):
    n_ret = int(n_ret)
    vent = int(vent)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, n_ret, vent, k, hold_max)

    spread_ret = ind["spread_ret"]
    upper = ind["upper_band"]
    lower = ind["lower_band"]
    a_illiquid = ind["a_illiquid"]
    b_illiquid = ind["b_illiquid"]

    valid = spread_ret.notna() & upper.notna() & lower.notna()

    cheap = valid & (spread_ret < lower) & a_illiquid
    expensive = valid & (spread_ret > upper) & b_illiquid

    # spread_ret cruza cero: signo actual distinto del signo previo (o cambia respecto a cero)
    prev_spread = spread_ret.shift(1)
    cross_zero = (
        spread_ret.notna()
        & prev_spread.notna()
        & (np.sign(spread_ret) != np.sign(prev_spread))
    )

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    cross_arr = cross_zero.to_numpy()

    for i in range(n):
        if position == 0:
            if cheap_arr[i] and not expensive_arr[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif expensive_arr[i] and not cheap_arr[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            should_exit = cross_arr[i] or (bars_in_trade >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short