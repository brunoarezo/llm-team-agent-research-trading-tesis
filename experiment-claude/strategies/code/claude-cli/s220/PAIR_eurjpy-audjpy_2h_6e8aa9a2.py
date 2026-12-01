import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_filter_q": (0.70, 0.99, "float"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_filter_q):
    # Alinear ambos marcos por índice común (sin usar datos futuros, solo intersección temporal)
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(lookback, min_periods=lookback).mean()
    std_a = log_a.rolling(lookback, min_periods=lookback).std()
    mean_b = log_b.rolling(lookback, min_periods=lookback).mean()
    std_b = log_b.rolling(lookback, min_periods=lookback).std()

    za = (log_a - mean_a) / std_a
    zb = (log_b - mean_b) / std_b

    # Spread: diferencia de precios normalizados por su propia media/desviación en la ventana
    spread = za - zb

    spread_mean = spread.rolling(lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(lookback, min_periods=lookback).std()

    # z-score del spread (mide cuán lejos está el spread de su propio comportamiento reciente)
    z_spread = (spread - spread_mean) / spread_std

    # Filtro de régimen: la desviación del spread no debe estar en su decil superior
    # de los últimos lookback*4 barras (evita entrar en dislocaciones de régimen roto)
    vol_window = lookback * 4
    vol_threshold = spread_std.rolling(vol_window, min_periods=vol_window).quantile(vol_filter_q)
    vol_ok = spread_std <= vol_threshold

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "za": za,
            "zb": zb,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z_spread": z_spread,
            "vol_threshold": vol_threshold,
            "vol_ok": vol_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_filter_q):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_filter_q)

    z = ind["z_spread"]
    vol_ok = ind["vol_ok"]
    n = len(z)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if bool(vol_vals[i]) and zi < -z_entry:
                long_entry[i] = True
                position = 1
                bars_in_trade = 0
            elif bool(vol_vals[i]) and zi > z_entry:
                short_entry[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if zi >= -z_exit or bars_in_trade >= hold_max:
                long_exit[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if zi <= z_exit or bars_in_trade >= hold_max:
                short_exit[i] = True
                position = 0
                bars_in_trade = 0

    idx = ind.index
    entradas_largo = pd.Series(long_entry, index=idx)
    salidas_largo = pd.Series(long_exit, index=idx)
    entradas_corto = pd.Series(short_entry, index=idx)
    salidas_corto = pd.Series(short_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto