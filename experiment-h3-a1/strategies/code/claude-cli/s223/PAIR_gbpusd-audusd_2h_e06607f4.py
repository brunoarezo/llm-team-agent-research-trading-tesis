import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (5, 40, "int"),
    "vol_n": (10, 60, "int"),
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
}


def _normalized_return(df, ret_n, vol_n):
    log_close = np.log(df["close"])
    cum_ret = log_close - log_close.shift(ret_n)
    bar_ret = log_close.diff()
    vol = bar_ret.rolling(vol_n).std()
    return cum_ret / vol


def indicators(df_a, df_b, ret_n, vol_n, z_n, z_in):
    norm_a = _normalized_return(df_a, ret_n, vol_n)
    norm_b = _normalized_return(df_b, ret_n, vol_n)

    spread = norm_a - norm_b
    spread_mean = spread.rolling(z_n).mean()
    spread_std = spread.rolling(z_n).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ret_n, vol_n, z_n, z_in):
    ind = indicators(df_a, df_b, ret_n, vol_n, z_n, z_in)
    z = ind["zscore"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    hold_max = z_n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        z_prev = z_vals[i - 1] if i > 0 else np.nan

        if position == 0:
            if zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            crossed_zero = False
            if not np.isnan(z_prev):
                if position == 1 and (z_prev < 0 <= zi):
                    crossed_zero = True
                elif position == -1 and (z_prev > 0 >= zi):
                    crossed_zero = True

            timed_out = bars_in_pos >= hold_max

            if position == 1 and (crossed_zero or timed_out):
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (crossed_zero or timed_out):
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short