import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 80, "int"),
    "slope_n": (5, 30, "int"),
    "exit_n": (10, 60, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, fast_n, slow_n, slope_n, exit_n, max_hold):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    # Pendiente de la media lenta sobre las últimas slope_n barras
    slow_ma_slope = slow_ma - slow_ma.shift(slope_n)

    # Régimen de tendencia alcista intacta
    trend_ok = (fast_ma > slow_ma) & (slow_ma_slope > 0)

    # Retroceso: el cierre tocó o perforó la media rápida en alguna de las últimas 3 barras
    touched_fast = (close <= fast_ma)
    pullback_recent = (
        touched_fast.rolling(3).max().astype(bool)
    )

    # Máximo de las exit_n barras previas (sin incluir la actual) -> objetivo de continuación
    prior_high = df["high"].shift(1).rolling(exit_n).max()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_slope"] = slow_ma_slope
    out["trend_ok"] = trend_ok
    out["pullback_recent"] = pullback_recent
    out["prior_high"] = prior_high
    return out


def generate_signals(df, fast_n, slow_n, slope_n, exit_n, max_hold):
    close = df["close"]
    ind = indicators(df, fast_n, slow_n, slope_n, exit_n, max_hold)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    trend_ok = ind["trend_ok"]
    pullback_recent = ind["pullback_recent"]
    prior_high = ind["prior_high"]

    # Disparo: el cierre vuelve por encima de la media rápida habiendo estado por debajo en la barra previa
    was_below_fast = close.shift(1) < fast_ma.shift(1)
    cross_back_above = (close > fast_ma) & was_below_fast

    entries = trend_ok & pullback_recent.shift(1).fillna(False).astype(bool) & cross_back_above
    entries = entries.fillna(False)

    # Salidas: objetivo de continuación (cierre supera el máximo previo), stop por pérdida de slow_ma,
    # o por tiempo máximo de max_hold barras desde la entrada.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    slow_ma_arr = slow_ma.to_numpy()
    prior_high_arr = prior_high.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target_hit = (not np.isnan(prior_high_arr[i])) and (close_arr[i] > prior_high_arr[i])
            stop_hit = (not np.isnan(slow_ma_arr[i])) and (close_arr[i] < slow_ma_arr[i])
            time_hit = bars_in_trade >= max_hold
            if target_hit or stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits