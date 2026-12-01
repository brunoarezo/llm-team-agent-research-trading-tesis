import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_disloc": (2, 12, "int"),
    "vent": (20, 200, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "frac": (0.1, 0.7, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df_a, df_b, n_disloc, vent, k_sigma, frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a.diff(n_disloc)
    r_b = log_b.diff(n_disloc)

    spread = r_a - r_b
    spread_std = spread.rolling(vent).std()

    ratio_ab = r_b.abs() / r_a.abs().replace(0.0, np.nan)

    session = pd.Series(df_a.index.date, index=df_a.index)
    session_b = pd.Series(df_b.index.date, index=df_b.index)
    same_session = session == session_b

    is_last_bar = session.ne(session.shift(-1)).where(
        session.notna(), False
    )
    # do not use shift(-1) for signal logic; only descriptive here
    is_last_bar[:] = False

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["ratio_ab"] = ratio_ab
    out["same_session"] = same_session
    return out


def generate_signals(df_a, df_b, n_disloc, vent, k_sigma, frac, hold_max):
    ind = indicators(df_a, df_b, n_disloc, vent, k_sigma, frac, hold_max)

    spread = ind["spread"]
    spread_std = ind["spread_std"]
    r_a = ind["r_a"]
    r_b = ind["r_b"]
    same_session = ind["same_session"]

    session = pd.Series(df_a.index.date, index=df_a.index)
    next_session = session.shift(-1)
    # identifying "not last bar of session" without peeking forward in time:
    # use groupby cumcount from the start instead, avoids shift(-1) leakage
    grp = session.groupby(session).cumcount()
    grp_size = session.map(session.value_counts())
    not_last_bar = (grp + 1) < grp_size

    valid = spread_std.notna() & same_session & not_last_bar

    one_sided_a = r_b.abs() <= frac * r_a.abs()
    one_sided_b = r_a.abs() <= frac * r_b.abs()

    cheap = (spread <= -k_sigma * spread_std) & one_sided_a & valid
    expensive = (spread >= k_sigma * spread_std) & one_sided_b & valid

    entradas_largo = cheap & ~expensive
    entradas_corto = expensive & ~cheap

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    spread_vals = spread.values
    std_vals = spread_std.values
    valid_vals = valid.values

    in_long = False
    in_short = False
    bars_in_long = 0
    bars_in_short = 0

    entradas_largo_vals = entradas_largo.values.copy()
    entradas_corto_vals = entradas_corto.values.copy()
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        s = spread_vals[i]
        sd = std_vals[i]
        v = valid_vals[i]

        if in_long:
            bars_in_long += 1
            exit_now = False
            if not np.isnan(s):
                if s >= 0:
                    exit_now = True
                elif not np.isnan(sd) and s <= -2 * k_sigma * sd:
                    exit_now = True
            if bars_in_long >= hold_max:
                exit_now = True
            if exit_now:
                salidas_largo_vals[i] = True
                in_long = False
                bars_in_long = 0
            entradas_largo_vals[i] = False
            entradas_corto_vals[i] = False

        elif in_short:
            bars_in_short += 1
            exit_now = False
            if not np.isnan(s):
                if s <= 0:
                    exit_now = True
                elif not np.isnan(sd) and s >= 2 * k_sigma * sd:
                    exit_now = True
            if bars_in_short >= hold_max:
                exit_now = True
            if exit_now:
                salidas_corto_vals[i] = True
                in_short = False
                bars_in_short = 0
            entradas_largo_vals[i] = False
            entradas_corto_vals[i] = False

        else:
            if entradas_largo_vals[i]:
                in_long = True
                bars_in_long = 0
                entradas_corto_vals[i] = False
            elif entradas_corto_vals[i]:
                in_short = True
                bars_in_short = 0
                entradas_largo_vals[i] = False

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto