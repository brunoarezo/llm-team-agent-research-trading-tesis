import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_banda": (60, 600, "int"),
    "pct_entrada": (3, 25, "int"),
    "pct_salida": (35, 65, "int"),
    "n_confirm": (1, 8, "int"),
    "hold_max": (5, 80, "int"),
}


def _percentile_rank(window: np.ndarray, value: float) -> float:
    n = window.shape[0]
    if n == 0 or np.isnan(value):
        return np.nan
    count_le = np.sum(window <= value)
    return 100.0 * count_le / n


def indicators(df_a, df_b, n_banda, pct_entrada, pct_salida, n_confirm, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = close_a / close_b

    n = len(ratio)
    ratio_pctl = np.full(n, np.nan)
    pctl_hi = np.full(n, np.nan)
    pctl_lo = np.full(n, np.nan)
    banda_bps = np.full(n, np.nan)
    rolling_median = np.full(n, np.nan)

    ratio_vals = ratio.to_numpy()

    for i in range(n):
        start = i - n_banda + 1
        if start < 0:
            continue
        window = ratio_vals[start:i + 1]
        if np.any(np.isnan(window)):
            continue
        current = ratio_vals[i]
        ratio_pctl[i] = _percentile_rank(window, current)
        p90 = np.percentile(window, 90)
        p10 = np.percentile(window, 10)
        pctl_hi[i] = p90
        pctl_lo[i] = p10
        med = np.median(window)
        rolling_median[i] = med
        if med != 0:
            banda_bps[i] = 10000.0 * (p90 - p10) / med

    below_median = ratio_vals < rolling_median
    confirm_count = np.zeros(n)
    streak = 0
    for i in range(n):
        if np.isnan(rolling_median[i]):
            streak = 0
            confirm_count[i] = np.nan
            continue
        if below_median[i]:
            streak += 1
        else:
            streak = 0
        confirm_count[i] = streak

    above_median = ratio_vals > rolling_median
    confirm_count_above = np.zeros(n)
    streak2 = 0
    for i in range(n):
        if np.isnan(rolling_median[i]):
            streak2 = 0
            confirm_count_above[i] = np.nan
            continue
        if above_median[i]:
            streak2 += 1
        else:
            streak2 = 0
        confirm_count_above[i] = streak2

    out = pd.DataFrame(
        {
            "ratio": ratio_vals,
            "ratio_pctl": ratio_pctl,
            "pctl_hi": pctl_hi,
            "pctl_lo": pctl_lo,
            "banda_bps": banda_bps,
            "rolling_median": rolling_median,
            "confirm_count_below": confirm_count,
            "confirm_count_above": confirm_count_above,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_banda, pct_entrada, pct_salida, n_confirm, hold_max):
    ind = indicators(df_a, df_b, n_banda, pct_entrada, pct_salida, n_confirm, hold_max)
    idx = ind.index
    n = len(ind)

    ratio_pctl = ind["ratio_pctl"].to_numpy()
    banda_bps = ind["banda_bps"].to_numpy()
    confirm_below = ind["confirm_count_below"].to_numpy()
    confirm_above = ind["confirm_count_above"].to_numpy()

    banda_min_bps = 50.0

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    bars_in_pos = 0

    for i in range(n):
        valid = not (np.isnan(ratio_pctl[i]) or np.isnan(banda_bps[i]))

        long_entry_cond = (
            valid
            and ratio_pctl[i] <= pct_entrada
            and confirm_below[i] >= n_confirm
            and banda_bps[i] >= banda_min_bps
        )
        short_entry_cond = (
            valid
            and ratio_pctl[i] >= (100 - pct_entrada)
            and confirm_above[i] >= n_confirm
            and banda_bps[i] >= banda_min_bps
        )

        if in_long:
            bars_in_pos += 1
            exit_cond = (valid and ratio_pctl[i] >= pct_salida) or (bars_in_pos >= hold_max)
            if exit_cond:
                salidas_largo[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            exit_cond = (valid and ratio_pctl[i] <= (100 - pct_salida)) or (bars_in_pos >= hold_max)
            if exit_cond:
                salidas_corto[i] = True
                in_short = False
                bars_in_pos = 0
        else:
            if long_entry_cond and not short_entry_cond:
                entradas_largo[i] = True
                in_long = True
                bars_in_pos = 0
            elif short_entry_cond and not long_entry_cond:
                entradas_corto[i] = True
                in_short = True
                bars_in_pos = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s