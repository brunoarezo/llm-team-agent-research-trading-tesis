import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rank_n": (8, 40, "int"),
    "low_pct": (5.0, 30.0, "float"),
    "mom_n": (2, 10, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, rank_n, low_pct, mom_n, hold_max):
    close = df["close"]

    # Percentil móvil del cierre actual dentro de las últimas rank_n barras cerradas
    # (incluye la barra actual como último dato de la ventana, sin mirar al futuro)
    def _pct_rank(window):
        current = window[-1]
        return (window < current).sum() / (len(window) - 1) * 100 if len(window) > 1 else 50.0

    close_pct_rank = close.rolling(window=rank_n, min_periods=rank_n).apply(_pct_rank, raw=True)

    # Media móvil simple de rank_n barras (usada como referencia de salida)
    sma_rank = close.rolling(window=rank_n, min_periods=rank_n).mean()

    # Retorno acumulado de las últimas mom_n barras (impulso ya materializado)
    mom_return = close.pct_change(periods=mom_n)

    out = pd.DataFrame(index=df.index)
    out["close_pct_rank"] = close_pct_rank
    out["sma_rank"] = sma_rank
    out["mom_return"] = mom_return
    return out


def generate_signals(df, rank_n, low_pct, mom_n, hold_max):
    close = df["close"]
    ind = indicators(df, rank_n, low_pct, mom_n, hold_max)

    close_pct_rank = ind["close_pct_rank"]
    sma_rank = ind["sma_rank"]
    mom_return = ind["mom_return"]

    valid = close_pct_rank.notna() & sma_rank.notna() & mom_return.notna()

    entry_condition = valid & (close_pct_rank <= low_pct) & (mom_return < 0)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_vals = entry_condition.values
    close_vals = close.values
    sma_vals = sma_rank.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            exit_signal = False
            if not np.isnan(sma_vals[i]) and close_vals[i] > sma_vals[i]:
                exit_signal = True
            if bars_since_entry >= hold_max:
                exit_signal = True
            if exit_signal:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits