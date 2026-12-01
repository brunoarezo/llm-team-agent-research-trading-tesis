import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (200, 1500, "int"),
    "p_low": (5.0, 30.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, p_low, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    spread = np.log(close_a) - np.log(close_b)

    min_periods = max(10, ventana // 5)

    def _pct_rank(window):
        w = window.to_numpy()
        last = w[-1]
        n = w.shape[0]
        rank = np.sum(w <= last)
        return 100.0 * rank / n

    percentile = spread.rolling(window=ventana, min_periods=min_periods).apply(
        _pct_rank, raw=False
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["percentile"] = percentile
    return out


def generate_signals(df_a, df_b, ventana, p_low, hold_max):
    ind = indicators(df_a, df_b, ventana, p_low, hold_max)
    percentile = ind["percentile"]
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    p_high = 100.0 - p_low

    valid = percentile.notna()
    prev_percentile = percentile.shift(1)

    raw_long_entry = valid & (percentile < p_low)
    raw_short_entry = valid & (percentile > p_high)

    # Cruce de vuelta a la media (50): la barra anterior estaba a un lado,
    # la actual cruza al otro lado o lo toca.
    cross_up_through_50 = (prev_percentile < 50.0) & (percentile >= 50.0)
    cross_down_through_50 = (prev_percentile > 50.0) & (percentile <= 50.0)
    exit_signal_raw = valid & prev_percentile.notna() & (cross_up_through_50 | cross_down_through_50)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    idx_list = idx
    for i in range(len(idx_list)):
        ts = idx_list[i]

        if state == 0:
            if raw_long_entry.iloc[i]:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif raw_short_entry.iloc[i]:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = bool(exit_signal_raw.iloc[i]) or (bars_in_pos >= hold_max)
            if do_exit:
                if state == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto