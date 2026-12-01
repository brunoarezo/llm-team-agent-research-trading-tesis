import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_lookback": (20, 300, "int"),
    "high_lookback": (60, 600, "int"),
    "dd_threshold": (0.05, 0.30, "float"),
    "reentry_band": (0.02, 0.20, "float"),
}


def indicators(df, trend_lookback, high_lookback, dd_threshold, reentry_band):
    close = df["close"]

    sma = close.rolling(trend_lookback, min_periods=trend_lookback).mean()
    rolling_max = close.rolling(high_lookback, min_periods=high_lookback).max()

    dd_from_high = (close / rolling_max) - 1.0  # <= 0
    circuit_threshold_price = rolling_max * (1.0 - dd_threshold)
    reentry_threshold_price = rolling_max * (1.0 - reentry_band)

    healthy = close >= circuit_threshold_price

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["rolling_max"] = rolling_max
    out["dd_from_high"] = dd_from_high
    out["circuit_threshold_price"] = circuit_threshold_price
    out["reentry_threshold_price"] = reentry_threshold_price
    out["healthy"] = healthy.astype(float)
    out["above_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, trend_lookback, high_lookback, dd_threshold, reentry_band):
    close = df["close"]
    n = len(df)

    ind = indicators(df, trend_lookback, high_lookback, dd_threshold, reentry_band)
    sma = ind["sma"]
    rolling_max = ind["rolling_max"]
    circuit_threshold_price = ind["circuit_threshold_price"]
    reentry_threshold_price = ind["reentry_threshold_price"]

    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()
    rmax_vals = rolling_max.to_numpy()
    circuit_vals = circuit_threshold_price.to_numpy()
    reentry_vals = reentry_threshold_price.to_numpy()

    valid = ~(np.isnan(sma_vals) | np.isnan(rmax_vals))

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    # True si la última salida de posición fue provocada por cortocircuito
    last_exit_was_circuit = False

    for i in range(n):
        if not valid[i]:
            continue

        c = close_vals[i]
        healthy = c >= circuit_vals[i]
        above_trend = c > sma_vals[i]
        reentry_ok = c >= reentry_vals[i]

        if in_position:
            # Prioridad: salida inmediata si entra en cortocircuito
            if not healthy:
                exits[i] = True
                in_position = False
                last_exit_was_circuit = True
            elif not above_trend:
                exits[i] = True
                in_position = False
                last_exit_was_circuit = False
        else:
            if healthy and above_trend:
                if last_exit_was_circuit:
                    if reentry_ok:
                        entries[i] = True
                        in_position = True
                else:
                    entries[i] = True
                    in_position = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s