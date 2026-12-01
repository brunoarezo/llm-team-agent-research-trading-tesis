import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_stats(df_a, df_b, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()
    z = (spread - mean) / std
    return spread, mean, std, z


def indicators(df_a, df_b, z_n, z_entry, z_exit, z_stop, hold_max):
    spread, mean, std, z = _spread_stats(df_a, df_b, z_n)

    vol_window = 500
    vol_pct = std.rolling(window=vol_window, min_periods=vol_window).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = np.log(df_a["close"])
    out["log_b"] = np.log(df_b["close"])
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["vol_pct"] = vol_pct
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]
    vol_pct = ind["vol_pct"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & vol_pct.notna()
    regime_ok = vol_pct <= 0.90

    long_entry_cond = valid & regime_ok & (z <= -z_entry)
    short_entry_cond = valid & regime_ok & (z >= z_entry)

    # Estado de posición simulado barra a barra para gestionar salidas por
    # z_exit, z_stop y hold_max de forma no anticipatoria.
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()
    long_entry_vals = long_entry_cond.to_numpy()
    short_entry_vals = short_entry_cond.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if position == 1:
            bars_in_pos += 1
            do_exit = False
            if vi and (abs(zi) <= z_exit):
                do_exit = True
            elif vi and (zi <= -z_stop):
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            do_exit = False
            if vi and (abs(zi) <= z_exit):
                do_exit = True
            elif vi and (zi >= z_stop):
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if vi and long_entry_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and short_entry_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short