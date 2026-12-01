import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (10, 120, "int"),
    "ratio_entry": (1.1, 2.5, "float"),
    "ratio_exit": (0.8, 1.5, "float"),
    "max_hold": (10, 120, "int"),
}


def _realized_vol(close, vol_window):
    ret = close.pct_change()
    return ret.rolling(vol_window, min_periods=vol_window).std()


def indicators(df_a, df_b, vol_window, ratio_entry, ratio_exit, max_hold):
    # df_a = msft, df_b = tsla (según orden de instrumentos de la idea)
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    rv_a = _realized_vol(close_a, vol_window)
    rv_b = _realized_vol(close_b, vol_window)

    # ratio de vol: tsla / msft (beta alta / beta baja)
    vol_ratio = rv_b / rv_a

    # ratio de precios msft/tsla, para detectar si la convergencia ya se hizo
    price_ratio = close_a / close_b
    price_ratio_rollmax = price_ratio.rolling(vol_window, min_periods=vol_window).max()
    price_ratio_rollmin = price_ratio.rolling(vol_window, min_periods=vol_window).min()

    out = pd.DataFrame(index=common_idx)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["rv_a"] = rv_a
    out["rv_b"] = rv_b
    out["vol_ratio"] = vol_ratio
    out["price_ratio"] = price_ratio
    out["price_ratio_rollmax"] = price_ratio_rollmax
    out["price_ratio_rollmin"] = price_ratio_rollmin
    return out


def generate_signals(df_a, df_b, vol_window, ratio_entry, ratio_exit, max_hold):
    ind = indicators(df_a, df_b, vol_window, ratio_entry, ratio_exit, max_hold)
    idx = ind.index
    n = len(idx)

    vol_ratio = ind["vol_ratio"]
    price_ratio = ind["price_ratio"]
    price_ratio_rollmax = ind["price_ratio_rollmax"]
    price_ratio_rollmin = ind["price_ratio_rollmin"]

    valid = vol_ratio.notna() & price_ratio_rollmax.notna() & price_ratio_rollmin.notna()

    # --- Lado largo del spread: comprar msft, vender tsla ---
    # El mercado paga una prima anormalmente alta por la beta de tsla (vol_ratio muy alto)
    # y la convergencia (price_ratio msft/tsla) todavía no ocurrió (no está en nuevo máximo)
    cond_long_entry = valid & (vol_ratio >= ratio_entry) & (price_ratio < price_ratio_rollmax)
    cond_long_exit_cheap = valid & (vol_ratio <= ratio_exit)

    # --- Lado corto del spread: vender msft, comprar tsla ---
    # Situación simétrica: msft relativamente mucho más volátil que tsla
    # (vol_ratio = rv_tsla/rv_msft anormalmente bajo) y sin nueva mínima ya hecha
    ratio_entry_short = 1.0 / ratio_entry
    ratio_exit_short = 1.0 / ratio_exit
    cond_short_entry = valid & (vol_ratio <= ratio_entry_short) & (price_ratio > price_ratio_rollmin)
    cond_short_exit_cheap = valid & (vol_ratio >= ratio_exit_short)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    cl = cond_long_entry.to_numpy()
    clx = cond_long_exit_cheap.to_numpy()
    cs = cond_short_entry.to_numpy()
    csx = cond_short_exit_cheap.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if cl[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif cs[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if clx[i] or bars_in_pos >= max_hold:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if csx[i] or bars_in_pos >= max_hold:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short