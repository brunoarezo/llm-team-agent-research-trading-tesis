import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (5, 40, "int"),
    "n_ventana": (60, 400, "int"),
    "pct": (0.75, 0.98, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_ret, n_ventana, pct, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a.diff(n_ret)
    r_n = log_b.diff(n_ret)

    diff_cheap = r_n - r_a       # positivo cuando NZD subió y AUD bajó -> A(audusd) barata
    diff_expensive = r_a - r_n   # positivo cuando AUD subió y NZD bajó -> A(audusd) cara

    min_p = max(10, n_ventana // 4)
    thr_cheap = diff_cheap.rolling(n_ventana, min_periods=min_p).quantile(pct)
    thr_expensive = diff_expensive.rolling(n_ventana, min_periods=min_p).quantile(pct)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_n": r_n,
            "diff_cheap": diff_cheap,
            "diff_expensive": diff_expensive,
            "thr_cheap": thr_cheap,
            "thr_expensive": thr_expensive,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_ret, n_ventana, pct, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_ventana, pct, hold_max)
    idx = ind.index
    n = len(idx)

    # Copias propias y escribibles: nunca se muta un array respaldado por pandas.
    r_a = ind["r_a"].to_numpy(copy=True)
    r_n = ind["r_n"].to_numpy(copy=True)
    diff_cheap = ind["diff_cheap"].to_numpy(copy=True)
    diff_expensive = ind["diff_expensive"].to_numpy(copy=True)
    thr_cheap = ind["thr_cheap"].to_numpy(copy=True)
    thr_expensive = ind["thr_expensive"].to_numpy(copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 sin posicion, 1 largo spread (compra A / vende B), -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        valid = not (
            np.isnan(r_a[i])
            or np.isnan(r_n[i])
            or np.isnan(thr_cheap[i])
            or np.isnan(thr_expensive[i])
        )

        exited_this_bar = False

        if state == 1:
            bars_in_pos += 1
            close_cond = (not np.isnan(diff_cheap[i])) and diff_cheap[i] <= 0.0
            time_cond = bars_in_pos >= hold_max
            if close_cond or time_cond:
                exits_long[i] = True
                state = 0
                bars_in_pos = 0
                exited_this_bar = True
        elif state == -1:
            bars_in_pos += 1
            close_cond = (not np.isnan(diff_expensive[i])) and diff_expensive[i] <= 0.0
            time_cond = bars_in_pos >= hold_max
            if close_cond or time_cond:
                exits_short[i] = True
                state = 0
                bars_in_pos = 0
                exited_this_bar = True

        if state == 0 and valid and not exited_this_bar:
            long_cond = (r_a[i] < 0.0) and (r_n[i] > 0.0) and (diff_cheap[i] > thr_cheap[i])
            short_cond = (r_a[i] > 0.0) and (r_n[i] < 0.0) and (diff_expensive[i] > thr_expensive[i])

            if long_cond and not short_cond:
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif short_cond and not long_cond:
                entries_short[i] = True
                state = -1
                bars_in_pos = 0

    entries_long_s = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long_s = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short_s = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short_s = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s