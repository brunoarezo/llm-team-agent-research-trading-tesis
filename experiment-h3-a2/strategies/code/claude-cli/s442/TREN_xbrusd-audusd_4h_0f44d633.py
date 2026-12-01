import pandas as pd
import numpy as np

PARAM_SPACE = {
    "eff_len": (8, 60, "int"),
    "eff_enter": (0.15, 0.6, "float"),
    "eff_exit": (-0.1, 0.3, "float"),
}


def _signed_efficiency(s, eff_len):
    net_change = s - s.shift(eff_len)
    abs_moves = s.diff().abs()
    sum_abs = abs_moves.rolling(window=eff_len, min_periods=eff_len).sum()
    eff = net_change / sum_abs.replace(0.0, np.nan)
    return eff


def indicators(df_a, df_b, eff_len, eff_enter, eff_exit):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    eff = _signed_efficiency(s, eff_len)

    out = pd.DataFrame(index=common_idx)
    out["spread"] = s
    out["signed_efficiency"] = eff
    out["eff_enter"] = eff_enter
    out["eff_exit"] = eff_exit
    return out


def generate_signals(df_a, df_b, eff_len, eff_enter, eff_exit):
    ind = indicators(df_a, df_b, eff_len, eff_enter, eff_exit)
    eff = ind["signed_efficiency"]

    valid = eff.notna()

    long_entries_raw = valid & (eff >= eff_enter)
    short_entries_raw = valid & (eff <= -eff_enter)

    long_exits_raw = valid & (eff < eff_exit)
    short_exits_raw = valid & (eff > -eff_exit)

    n = len(eff)
    entradas_largo = pd.Series(False, index=eff.index)
    salidas_largo = pd.Series(False, index=eff.index)
    entradas_corto = pd.Series(False, index=eff.index)
    salidas_corto = pd.Series(False, index=eff.index)

    state = 0  # 0 = flat, 1 = long spread, -1 = short spread

    long_entry_arr = long_entries_raw.to_numpy()
    short_entry_arr = short_entries_raw.to_numpy()
    long_exit_arr = long_exits_raw.to_numpy()
    short_exit_arr = short_exits_raw.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if state == 0:
            if long_entry_arr[i]:
                el[i] = True
                state = 1
            elif short_entry_arr[i]:
                es[i] = True
                state = -1
        elif state == 1:
            if long_exit_arr[i]:
                xl[i] = True
                state = 0
        elif state == -1:
            if short_exit_arr[i]:
                xs[i] = True
                state = 0

    entradas_largo = pd.Series(el, index=eff.index)
    salidas_largo = pd.Series(xl, index=eff.index)
    entradas_corto = pd.Series(es, index=eff.index)
    salidas_corto = pd.Series(xs, index=eff.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto