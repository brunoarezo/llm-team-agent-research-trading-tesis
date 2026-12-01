import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "casc_min": (1.0, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _common(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx], idx


def _atr(df, n=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df_a, df_b, z_win, z_in, z_out, casc_min, hold_max):
    a, b, idx = _common(df_a, df_b)

    s = np.log(a["close"]) - np.log(b["close"])
    mean_s = s.rolling(z_win, min_periods=z_win).mean()
    std_s = s.rolling(z_win, min_periods=z_win).std()
    z = (s - mean_s) / std_s.replace(0, np.nan)

    casc_n = 3
    ret_a = a["close"].pct_change()
    ret_b = b["close"].pct_change()
    min_ret_a = ret_a.rolling(casc_n, min_periods=casc_n).min()
    min_ret_b = ret_b.rolling(casc_n, min_periods=casc_n).min()

    atr_a = _atr(a, 20)
    atr_b = _atr(b, 20)
    atr_pct_a = atr_a / a["close"].shift(1)
    atr_pct_b = atr_b / b["close"].shift(1)

    cascade_a = min_ret_a < (-casc_min * atr_pct_a)
    cascade_b = min_ret_b < (-casc_min * atr_pct_b)
    cascade = (cascade_a | cascade_b).fillna(False)

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    is_weekend = dow.isin([5, 6])
    is_night = ~((hour >= 13) & (hour < 21))
    illiquid_window = (is_weekend | is_night).fillna(False)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["z"] = z
    out["cascade"] = cascade
    out["illiquid_window"] = illiquid_window
    out["min_ret_a"] = min_ret_a
    out["min_ret_b"] = min_ret_b
    out["atr_pct_a"] = atr_pct_a
    out["atr_pct_b"] = atr_pct_b

    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, casc_min, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, casc_min, hold_max)
    idx = ind.index

    z = ind["z"]
    cascade = ind["cascade"]
    illiquid = ind["illiquid_window"]

    valid = z.notna()

    cheap = (z < -z_in) & cascade & illiquid & valid
    expensive = (z > z_in) & cascade & illiquid & valid

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_stop = z_in + 1.5

    in_long = False
    in_short = False
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    for i in range(len(idx)):
        zi = z_vals[i]
        valid_i = not np.isnan(zi)

        if in_long:
            bars_in_pos += 1
            close_cond = valid_i and (abs(zi) < z_out)
            stop_cond = valid_i and (abs(zi) > z_stop)
            time_cond = bars_in_pos >= hold_max
            if close_cond or stop_cond or time_cond:
                exits_long.iloc[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            close_cond = valid_i and (abs(zi) < z_out)
            stop_cond = valid_i and (abs(zi) > z_stop)
            time_cond = bars_in_pos >= hold_max
            if close_cond or stop_cond or time_cond:
                exits_short.iloc[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                in_long = True
                bars_in_pos = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                in_short = True
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short