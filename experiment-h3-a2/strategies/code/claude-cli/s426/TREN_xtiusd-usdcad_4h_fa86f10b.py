import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (3, 20, "int"),
    "slow_ma": (15, 80, "int"),
    "confirm_bars": (1, 6, "int"),
}


def _spread(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[common_idx, "close"].astype(float)
    b = df_b.loc[common_idx, "close"].astype(float)
    s = np.log(a) - np.log(b)
    return s, common_idx


def indicators(df_a, df_b, fast_ma, slow_ma, confirm_bars):
    s, idx = _spread(df_a, df_b)

    fast = s.rolling(window=fast_ma, min_periods=fast_ma).mean()
    slow = s.rolling(window=slow_ma, min_periods=slow_ma).mean()
    rolling_min = s.rolling(window=slow_ma, min_periods=slow_ma).min()

    above = fast > slow
    below = fast < slow

    above_confirmed = above.rolling(window=confirm_bars, min_periods=confirm_bars).sum() == confirm_bars
    below_confirmed = below.rolling(window=confirm_bars, min_periods=confirm_bars).sum() == confirm_bars

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["fast_ma_val"] = fast
    out["slow_ma_val"] = slow
    out["rolling_min"] = rolling_min
    out["above"] = above
    out["below"] = below
    out["above_confirmed"] = above_confirmed
    out["below_confirmed"] = below_confirmed

    return out


def generate_signals(df_a, df_b, fast_ma, slow_ma, confirm_bars):
    ind = indicators(df_a, df_b, fast_ma, slow_ma, confirm_bars)

    above_confirmed = ind["above_confirmed"].fillna(False)
    below_confirmed = ind["below_confirmed"].fillna(False)

    above_confirmed_prev = above_confirmed.shift(1).fillna(False)
    below_confirmed_prev = below_confirmed.shift(1).fillna(False)

    # Entrada en largo del spread: confirmación de cruce al alza que no existía en la barra previa
    entries_long = above_confirmed & (~above_confirmed_prev)

    # Entrada en corto del spread: confirmación de cruce a la baja que no existía en la barra previa
    entries_short = below_confirmed & (~below_confirmed_prev)

    # Salidas de largo: cruce a la baja confirmado, o el spread cae por debajo del mínimo de las últimas slow_ma barras
    below_min = ind["spread"] < ind["rolling_min"]
    exits_long = below_confirmed | below_min.fillna(False)

    # Salidas de corto: cruce al alza confirmado (fin del régimen 'caro')
    exits_short = above_confirmed.copy()

    # Garantizar exclusividad entre entradas largo/corto en la misma barra:
    # si ambas coinciden (caso degenerado), prioriza ninguna señal esa barra.
    conflict_entries = entries_long & entries_short
    entries_long = entries_long & (~conflict_entries)
    entries_short = entries_short & (~conflict_entries)

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_long = exits_long.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short