import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_n": (100, 400, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "ret_n": (3, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, look_n, entry_z, exit_z, ret_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a - log_b
    mean_s = s.rolling(look_n, min_periods=look_n).mean()
    std_s = s.rolling(look_n, min_periods=look_n).std()
    z = (s - mean_s) / std_s

    # movimiento absoluto acumulado de cada pata en las ultimas ret_n barras
    ret_a = log_a.diff().abs().rolling(ret_n, min_periods=ret_n).sum()
    ret_b = log_b.diff().abs().rolling(ret_n, min_periods=ret_n).sum()

    # volatilidad realizada del spread sobre una ventana corta (look_n/5)
    short_n = max(int(look_n / 5), 2)
    spread_diff = s.diff()
    vol_short = spread_diff.rolling(short_n, min_periods=short_n).std()

    # percentil historico (expandido, solo con info pasada) de esa vol corta
    vol_rank = vol_short.expanding(min_periods=look_n).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["vol_short"] = vol_short
    out["vol_rank"] = vol_rank

    return out


def generate_signals(df_a, df_b, look_n, entry_z, exit_z, ret_n, hold_max):
    ind = indicators(df_a, df_b, look_n, entry_z, exit_z, ret_n, hold_max)

    z = ind["z"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]
    vol_rank = ind["vol_rank"]

    valid = z.notna() & ret_a.notna() & ret_b.notna() & vol_rank.notna()

    # decil superior de volatilidad realizada del spread -> episodio de ruptura
    high_vol_regime = vol_rank >= 0.9

    # spread barato: cae porque brent (A) se movio mas que wti (B)
    cheap = (z < -entry_z) & (ret_a > ret_b) & (~high_vol_regime) & valid
    # spread caro: sube porque brent (A) se movio mas que wti (B)
    expensive = (z > entry_z) & (ret_a > ret_b) & (~high_vol_regime) & valid

    entries_long = cheap & (~expensive)
    entries_short = expensive & (~cheap)

    exit_cond = (z.abs() < exit_z) & z.notna()

    n = len(z)
    exits_long = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    idx = z.index
    el = entries_long.values
    es = entries_short.values
    exc = exit_cond.values
    xl = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if exc[i] or bars_in_pos >= hold_max:
                xl[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if exc[i] or bars_in_pos >= hold_max:
                xs[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if el[i]:
                in_long = True
                bars_in_pos = 0
            elif es[i]:
                in_short = True
                bars_in_pos = 0

    exits_long = pd.Series(xl, index=idx)
    exits_short = pd.Series(xs, index=idx)

    # asegurar exclusividad total entre las cuatro series
    entries_long = entries_long & (~entries_short)
    entries_short = entries_short & (~entries_long)
    exits_long = exits_long & (~entries_long) & (~entries_short)
    exits_short = exits_short & (~entries_long) & (~entries_short)

    return entries_long, exits_long, entries_short, exits_short