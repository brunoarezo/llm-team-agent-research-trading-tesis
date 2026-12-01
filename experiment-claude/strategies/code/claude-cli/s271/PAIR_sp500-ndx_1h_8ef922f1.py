import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 30, "int"),
    "d_umbral": (0.3, 3.0, "float"),
    "min_mag": (0.1, 2.0, "float"),
    "hold_max": (3, 60, "int"),
    "exit_umbral": (0.0, 1.5, "float"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    r1 = high - low
    r2 = (high - prev_close).abs()
    r3 = (low - prev_close).abs()
    tr = pd.concat([r1, r2, r3], axis=1).max(axis=1)
    return tr


def _normalized_returns(df, atr_window):
    close = df["close"]
    ret = close.pct_change()
    tr = _true_range(df)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    atr_pct = atr / close
    # se usa el ATR% de la barra anterior para no mezclar el retorno de
    # la barra actual con un rango que la incluye a ella misma
    atr_pct_prev = atr_pct.shift(1)
    atr_pct_prev = atr_pct_prev.where(atr_pct_prev > 0, np.nan)
    norm_ret = ret / atr_pct_prev
    return ret.copy(), atr.copy(), norm_ret.copy()


def indicators(df_a, df_b, atr_window, d_umbral, min_mag, hold_max, exit_umbral):
    idx = df_a.index

    ret_a, atr_a, norm_ret_a = _normalized_returns(df_a, atr_window)
    ret_b, atr_b, norm_ret_b = _normalized_returns(df_b, atr_window)

    diff = (norm_ret_b - norm_ret_a).reindex(idx)

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a.reindex(idx)
    out["ret_b"] = ret_b.reindex(idx)
    out["atr_a"] = atr_a.reindex(idx)
    out["atr_b"] = atr_b.reindex(idx)
    out["norm_ret_a"] = norm_ret_a.reindex(idx)
    out["norm_ret_b"] = norm_ret_b.reindex(idx)
    out["diff_norm_ret"] = diff
    return out


def generate_signals(df_a, df_b, atr_window, d_umbral, min_mag, hold_max, exit_umbral):
    idx = df_a.index
    n = len(idx)

    ind = indicators(df_a, df_b, atr_window, d_umbral, min_mag, hold_max, exit_umbral)

    diff = ind["diff_norm_ret"].to_numpy(dtype=float, copy=True)
    norm_ret_a = ind["norm_ret_a"].to_numpy(dtype=float, copy=True)
    norm_ret_b = ind["norm_ret_b"].to_numpy(dtype=float, copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_sign = 0.0
    cum_diff = 0.0
    bars_in_pos = 0

    for i in range(n):
        d = diff[i]
        ra = norm_ret_a[i]
        rb = norm_ret_b[i]

        if np.isnan(d) or np.isnan(ra) or np.isnan(rb):
            continue

        if position == 0:
            cond_long = (d > d_umbral) and (abs(rb) > min_mag)
            cond_short = (d < -d_umbral) and (abs(ra) > min_mag)

            if cond_long and not cond_short:
                entradas_largo[i] = True
                position = 1
                entry_sign = 1.0
                cum_diff = d
                bars_in_pos = 1
            elif cond_short and not cond_long:
                entradas_corto[i] = True
                position = -1
                entry_sign = -1.0
                cum_diff = d
                bars_in_pos = 1
        else:
            bars_in_pos += 1
            cum_diff += d
            reverted = (cum_diff * entry_sign) <= exit_umbral
            timed_out = bars_in_pos >= hold_max

            if reverted or timed_out:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                entry_sign = 0.0
                cum_diff = 0.0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto