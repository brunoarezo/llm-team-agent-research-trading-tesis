import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_filtro": (5, 40, "int"),
    "n_tendencia": (30, 150, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_filtro, n_tendencia, hold_bars):
    close = df["close"]

    sma_filtro = close.rolling(n_filtro).mean()
    sma_tendencia = close.rolling(n_tendencia).mean()

    roll_max_filtro = close.rolling(n_filtro).max()
    roll_min_filtro = close.rolling(n_filtro).min()

    weekday = df.index.weekday

    out = pd.DataFrame(index=df.index)
    out["sma_filtro"] = sma_filtro
    out["sma_tendencia"] = sma_tendencia
    out["roll_max_filtro"] = roll_max_filtro
    out["roll_min_filtro"] = roll_min_filtro
    out["weekday"] = weekday
    return out


def generate_signals(df, n_filtro, n_tendencia, hold_bars):
    close = df["close"]
    n = len(df)

    sma_filtro = close.rolling(n_filtro).mean()
    sma_tendencia = close.rolling(n_tendencia).mean()
    roll_max_filtro = close.rolling(n_filtro).max()
    roll_min_filtro = close.rolling(n_filtro).min()

    weekday = pd.Series(df.index.weekday, index=df.index)

    # Estado calculado con la barra anterior cerrada (no usa la barra actual)
    prev_close = close.shift(1)
    prev_sma_filtro = sma_filtro.shift(1)
    prev_sma_tendencia = sma_tendencia.shift(1)
    prev_roll_max = roll_max_filtro.shift(1)
    prev_roll_min = roll_min_filtro.shift(1)

    is_target_day = weekday.isin([1, 2])  # martes=1, miercoles=2

    pullback_in_uptrend = (
        (prev_close < prev_sma_filtro) & (prev_close > prev_sma_tendencia)
    )

    entry_cond = (
        is_target_day
        & pullback_in_uptrend
        & prev_sma_filtro.notna()
        & prev_sma_tendencia.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entry_cond.to_numpy())[0]

    close_vals = close.to_numpy()
    target_vals = prev_roll_max.to_numpy()
    stop_vals = prev_roll_min.to_numpy()

    in_position = False
    position_end_block = -1  # evita solapar entradas mientras hay posicion abierta

    for i in entry_idx:
        if in_position and i < position_end_block:
            continue

        entries.iloc[i] = True
        in_position = True

        target = target_vals[i]
        stop = stop_vals[i]

        exit_i = None
        max_hold_i = min(i + hold_bars, n - 1)

        for j in range(i + 1, max_hold_i + 1):
            c = close_vals[j]
            if not np.isnan(target) and c >= target:
                exit_i = j
                break
            if not np.isnan(stop) and c <= stop:
                exit_i = j
                break

        if exit_i is None:
            exit_i = max_hold_i

        exits.iloc[exit_i] = True
        position_end_block = exit_i + 1
        in_position = False

    return entries, exits