import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (30, 120, "int"),
    "n_fast": (5, 25, "int"),
    "r": (2, 8, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_slow, n_fast, r, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma_slow = close.rolling(n_slow).mean()
    sma_fast = close.rolling(n_fast).mean()

    trend_up = (close > sma_slow).astype(int)
    below_fast = (close < sma_fast).astype(int)

    # número de barras consecutivas por debajo de sma_fast (sin usar futuro)
    grp = (below_fast != below_fast.shift(1)).cumsum()
    consec_below_fast = below_fast.groupby(grp).cumsum()

    bullish_bar = (close > open_).astype(int)

    # máximo de las últimas n_fast barras (excluye la barra actual)
    prior_high_n_fast = high_roll = df["high"].shift(1).rolling(n_fast).max()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["trend_up"] = trend_up
    out["consec_below_fast"] = consec_below_fast
    out["bullish_bar"] = bullish_bar
    out["prior_high_n_fast"] = prior_high_n_fast
    return out


def generate_signals(df, n_slow, n_fast, r, hold_max):
    close = df["close"]
    ind = indicators(df, n_slow, n_fast, r, hold_max)

    trend_up = ind["trend_up"] == 1
    # el retroceso ya se materializó: al menos r barras consecutivas por debajo de sma_fast
    # justo antes de la barra actual (no incluye la barra actual, que ya rompe al alza)
    prev_consec = ind["consec_below_fast"].shift(1)
    pullback_done = prev_consec >= r
    first_bullish = ind["bullish_bar"] == 1

    entries = (trend_up & pullback_done & first_bullish).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    prior_high = ind["prior_high_n_fast"].to_numpy()
    sma_slow_arr = ind["sma_slow"].to_numpy()
    close_arr = close.to_numpy()

    in_pos = False
    pos_start = -1
    target_high = np.nan

    exits_arr = np.zeros(n, dtype=bool)
    entries_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_pos:
            if i in entries_set:
                in_pos = True
                pos_start = i
                target_high = prior_high[i]
            continue
        # en posición: evaluar condiciones de salida en la barra i (i > pos_start)
        bars_held = i - pos_start
        cond_target = (not np.isnan(target_high)) and (close_arr[i] > target_high)
        cond_time = bars_held >= hold_max
        cond_trend_break = (not np.isnan(sma_slow_arr[i])) and (close_arr[i] < sma_slow_arr[i])

        if cond_target or cond_time or cond_trend_break:
            exits_arr[i] = True
            in_pos = False
            pos_start = -1
            target_high = np.nan
            # permitir posible nueva entrada en la misma barra si señal activa
            if i in entries_set:
                in_pos = True
                pos_start = i
                target_high = prior_high[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits