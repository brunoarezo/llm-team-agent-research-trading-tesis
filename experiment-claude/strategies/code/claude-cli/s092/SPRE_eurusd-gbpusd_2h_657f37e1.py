import pandas as pd
import numpy as np

PARAM_SPACE = {
    "acum_win": (5, 40, "int"),
    "z_win": (20, 150, "int"),
    "trend_win": (100, 500, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _norm_cum_returns(df, acum_win):
    log_ret = np.log(df["close"]).diff()
    vol = log_ret.rolling(acum_win, min_periods=acum_win).std()
    cum_ret = log_ret.rolling(acum_win, min_periods=acum_win).sum()
    r = cum_ret / vol
    return r.replace([np.inf, -np.inf], np.nan)


def indicators(df_a, df_b, acum_win, z_win, trend_win, z_in, hold_max):
    r_a = _norm_cum_returns(df_a, acum_win)
    r_b = _norm_cum_returns(df_b, acum_win)

    d = r_a - r_b

    d_mean = d.rolling(z_win, min_periods=z_win).mean()
    d_std = d.rolling(z_win, min_periods=z_win).std()
    z = (d - d_mean) / d_std
    z = z.replace([np.inf, -np.inf], np.nan)

    trend_mean = d.rolling(trend_win, min_periods=trend_win).mean()
    trend_std = d.rolling(trend_win, min_periods=trend_win).std()
    trend_strength = (trend_mean.abs() / trend_std).replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["z"] = z
    out["trend_mean"] = trend_mean
    out["trend_std"] = trend_std
    out["trend_strength"] = trend_strength
    return out


def generate_signals(df_a, df_b, acum_win, z_win, trend_win, z_in, hold_max):
    ind = indicators(df_a, df_b, acum_win, z_win, trend_win, z_in, hold_max)
    z = ind["z"]
    trend_strength = ind["trend_strength"]

    trend_max = 1.0  # umbral fijo interno: régimen no-tendencial si |media|/desv < 1

    valid = z.notna() & trend_strength.notna()
    regime_ok = valid & (trend_strength < trend_max)

    raw_long = regime_ok & (z < -z_in)
    raw_short = regime_ok & (z > z_in)

    z_prev = z.shift(1)
    exit_long_cross = valid & (z_prev < 0) & (z >= 0)
    exit_short_cross = valid & (z_prev > 0) & (z <= 0)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    idx = df_a.index
    rl = raw_long.values
    rs = raw_short.values
    exlc = exit_long_cross.values
    exsc = exit_short_cross.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 1:
            bars_in_pos += 1
            if exlc[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exsc[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if rl[i] and not rs[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif rs[i] and not rl[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short