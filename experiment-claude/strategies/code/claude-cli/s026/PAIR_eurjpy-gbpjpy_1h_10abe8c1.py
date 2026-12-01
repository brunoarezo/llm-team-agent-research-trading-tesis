import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_bars": (5, 100, "int"),
    "vol_lookback": (250, 750, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_bars, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    spread_mean = spread.rolling(lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(lookback, min_periods=lookback).std()

    zscore = (spread - spread_mean) / spread_std

    vol_threshold = spread_std.rolling(
        vol_lookback, min_periods=max(30, vol_lookback // 5)
    ).quantile(0.20)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_bars, vol_lookback):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_bars, vol_lookback)

    z_vals = ind["zscore"].to_numpy()
    std_vals = ind["spread_std"].to_numpy()
    thr_vals = ind["vol_threshold"].to_numpy()

    n = len(df_a.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0
    prev_z = np.nan

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)
        vol_ok = (
            not np.isnan(std_vals[i])
            and not np.isnan(thr_vals[i])
            and std_vals[i] > thr_vals[i]
        )

        if state == 0:
            if valid and vol_ok and not np.isnan(prev_z):
                cruzo_abajo = (zi < -entry_z) and (prev_z >= -entry_z)
                cruzo_arriba = (zi > entry_z) and (prev_z <= entry_z)
                if cruzo_abajo:
                    entradas_largo[i] = True
                    state = 1
                    bars_in_trade = 0
                elif cruzo_arriba:
                    entradas_corto[i] = True
                    state = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            reversion = valid and (abs(zi) < exit_z)
            tiempo_agotado = bars_in_trade >= max_bars
            if state == 1 and (reversion or tiempo_agotado):
                salidas_largo[i] = True
                state = 0
                bars_in_trade = 0
            elif state == -1 and (reversion or tiempo_agotado):
                salidas_corto[i] = True
                state = 0
                bars_in_trade = 0

        if valid:
            prev_z = zi

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )