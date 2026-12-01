import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (4, 24, "int"),
    "hist_n": (100, 1000, "int"),
    "pct_in": (2.0, 25.0, "float"),
    "hold_max": (5, 60, "int"),
    "min_wick_ratio": (0.0, 0.5, "float"),
}


def indicators(df, ret_n, hist_n, pct_in, hold_max, min_wick_ratio):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    # Retorno acumulado de ret_n barras cerradas (sin mirar adelante)
    ret = close / close.shift(ret_n) - 1.0

    # Percentil histórico móvil (expansivo-móvil) del retorno actual dentro
    # de la ventana de las últimas hist_n observaciones de `ret`, usando solo
    # datos ya cerrados (min_periods evita señales prematuras sin historia).
    min_hist = max(ret_n * 3, 30)

    def _pct_rank(window):
        arr = window[:-1]
        if arr.size == 0:
            return np.nan
        current = window[-1]
        if np.isnan(current):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            return np.nan
        return 100.0 * (valid < current).sum() / valid.size

    pct_rank = ret.rolling(window=hist_n, min_periods=min_hist).apply(
        _pct_rank, raw=True
    )

    # Mediana histórica móvil del retorno (excluyendo la barra actual vía shift)
    median_hist = ret.shift(1).rolling(window=hist_n, min_periods=min_hist).median()

    # Posición del cierre dentro del rango de la barra (0 = en el mínimo, 1 = en el máximo)
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range
    close_pos_in_range = close_pos_in_range.fillna(0.0)

    out = pd.DataFrame(index=df.index)
    out["ret_n_return"] = ret
    out["pct_rank"] = pct_rank
    out["median_hist"] = median_hist
    out["close_pos_in_range"] = close_pos_in_range
    return out


def generate_signals(df, ret_n, hist_n, pct_in, hold_max, min_wick_ratio):
    ind = indicators(df, ret_n, hist_n, pct_in, hold_max, min_wick_ratio)

    ret = ind["ret_n_return"]
    pct_rank = ind["pct_rank"]
    median_hist = ind["median_hist"]
    close_pos = ind["close_pos_in_range"]

    valid = pct_rank.notna() & median_hist.notna()

    entry_condition = (
        valid
        & (pct_rank < pct_in)
        & (close_pos > min_wick_ratio)
    )

    exit_condition_signal = valid & (ret > median_hist)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond_arr = entry_condition.to_numpy()
    exit_cond_arr = exit_condition_signal.to_numpy()

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_cond_arr[i] or bars_since_entry >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits