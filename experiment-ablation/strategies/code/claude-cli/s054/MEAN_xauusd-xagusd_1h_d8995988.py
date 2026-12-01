import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),      # ventana para media/desviacion movil del spread
    "z_entry": (1.0, 3.0, "float"),    # umbral de z-score para entrar
    "z_exit": (0.0, 1.5, "float"),     # umbral de z-score para salir (reversion a la media)
    "shock_bars": (1, 10, "int"),      # barras hacia atras para medir la velocidad del movimiento
    "max_hold": (5, 60, "int"),        # barras maximas en posicion
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, shock_bars, max_hold):
    # df_a = xauusd, df_b = xagusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()
    z = (spread - spread_mean) / spread_std

    # velocidad reciente del z-score: cuanto se movio en las ultimas shock_bars barras
    z_shock = z - z.shift(shock_bars)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "z_shock": z_shock,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, shock_bars, max_hold):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, shock_bars, max_hold)
    z = ind["z"]
    z_shock = ind["z_shock"]
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    zs_vals = z_shock.values

    for i in range(n):
        zi = z_vals[i]
        zsi = zs_vals[i]

        if np.isnan(zi) or np.isnan(zsi):
            continue

        was_flat = position == 0

        if position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= max_hold:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= max_hold:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        # solo se evalua una nueva entrada si al INICIO de la barra estabamos planos,
        # para no mezclar salida y entrada del lado contrario en la misma barra
        if was_flat:
            if zi < -z_entry and zsi < -1.0:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and zsi > 1.0:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto