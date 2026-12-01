import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win": (10, 60, "int"),
    "pct_lo": (5.0, 25.0, "float"),
    "shock": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _percentile_rank(x):
    # x llega como array (posiblemente de solo lectura) desde rolling.apply.
    # Solo se lee, nunca se muta in-place (evita "assignment destination is read-only").
    last = x[-1]
    return float(np.mean(x <= last))


def indicators(df_a, df_b, win, pct_lo, shock, hold_max):
    win = int(win)
    half_win = max(2, win // 2)
    long_win = max(win * 3, win + 1)

    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))
    diff = ret_a - ret_b

    res = diff.rolling(window=win, min_periods=win).sum()
    median_res = res.rolling(window=win, min_periods=win).median()
    diff_std = diff.rolling(window=long_win, min_periods=long_win).std(ddof=0)

    pct_rank = res.rolling(window=long_win, min_periods=long_win).apply(
        _percentile_rank, raw=True
    )

    dev_sign = np.sign(res - median_res)
    dev_sign_prev = dev_sign.shift(1)
    crossed = dev_sign.ne(dev_sign_prev) & dev_sign.notna() & dev_sign_prev.notna()
    coint_alive = crossed.rolling(window=half_win, min_periods=1).max().fillna(0.0)

    shock_level = diff / diff_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["diff"] = diff
    out["res"] = res
    out["median_res"] = median_res
    out["diff_std"] = diff_std
    out["pct_rank"] = pct_rank
    out["shock_level"] = shock_level
    out["coint_alive"] = coint_alive
    return out


def generate_signals(df_a, df_b, win, pct_lo, shock, hold_max):
    win = int(win)
    hold_max = int(hold_max)
    pct_lo_frac = float(pct_lo) / 100.0
    shock = float(shock)

    ind = indicators(df_a, df_b, win, pct_lo, shock, hold_max)
    idx = ind.index
    n = len(idx)

    res = ind["res"].to_numpy()
    median_res = ind["median_res"].to_numpy()
    pct_rank = ind["pct_rank"].to_numpy()
    shock_level = ind["shock_level"].to_numpy()
    coint_alive = ind["coint_alive"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 sin posicion, 1 largo spread (compra A / vende B), -1 corto spread
    bars_in_trade = 0

    for i in range(n):
        valid = (
            not math.isnan(res[i])
            and not math.isnan(median_res[i])
            and not math.isnan(pct_rank[i])
            and not math.isnan(shock_level[i])
        )

        reverted_up = valid and (res[i] >= median_res[i])
        reverted_down = valid and (res[i] <= median_res[i])
        break_down_more = valid and (shock_level[i] <= -shock)
        break_up_more = valid and (shock_level[i] >= shock)

        exited_this_bar = False

        if position == 1:
            bars_in_trade += 1
            if reverted_up or (bars_in_trade >= hold_max) or break_down_more:
                salidas_largo[i] = True
                position = 0
                bars_in_trade = 0
                exited_this_bar = True
        elif position == -1:
            bars_in_trade += 1
            if reverted_down or (bars_in_trade >= hold_max) or break_up_more:
                salidas_corto[i] = True
                position = 0
                bars_in_trade = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            cheap = (
                valid
                and (pct_rank[i] <= pct_lo_frac)
                and (shock_level[i] <= -shock)
                and (coint_alive[i] > 0.0)
            )
            expensive = (
                valid
                and (pct_rank[i] >= 1.0 - pct_lo_frac)
                and (shock_level[i] >= shock)
                and (coint_alive[i] > 0.0)
            )

            if cheap:
                entradas_largo[i] = True
                position = 1
                bars_in_trade = 0
            elif expensive:
                entradas_corto[i] = True
                position = -1
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto