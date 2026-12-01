import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),      # ventana para media/desv del z-score del spread
    "z_entry": (1.0, 3.0, "float"),    # umbral de z-score para entrar (dislocacion)
    "z_exit": (0.0, 1.5, "float"),     # umbral de z-score para salir (reversion)
    "hold_max": (10, 100, "int"),      # barras maximas en posicion (aprox 1 dia = 48 barras de 30min)
    "slope_min": (0.0, 1.0, "float"),  # cambio minimo de z-score en la barra de senal que confirma frenada
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, slope_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(lookback, min_periods=lookback).std()
    zscore = (spread - spread_mean) / spread_std
    zscore_delta = zscore.diff()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["zscore_delta"] = zscore_delta
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, slope_min):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, slope_min)
    z = ind["zscore"]
    dz = ind["zscore_delta"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    dz_vals = dz.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        dzi = dz_vals[i]
        if np.isnan(zi) or np.isnan(dzi):
            continue

        if position == 0:
            # spread barato y la caida se ha frenado (z sube desde el minimo)
            if zi < -z_entry and dzi > slope_min:
                entries_long.iat[i] = True
                position = 1
                bars_in_pos = 0
            # spread caro y la subida se ha frenado (z baja desde el maximo)
            elif zi > z_entry and dzi < -slope_min:
                entries_short.iat[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_long.iat[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short