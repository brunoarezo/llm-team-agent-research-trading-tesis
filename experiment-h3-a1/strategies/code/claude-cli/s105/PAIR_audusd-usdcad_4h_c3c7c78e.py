import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"].astype(float))
    log_b = np.log(df_b["close"].astype(float))

    # Suma (no diferencia): usdcad cotiza invertido respecto al bloque commodity,
    # así que la suma de log-precios cancela el factor dólar común.
    spread = log_a + log_b

    spread_mean = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    spread_std = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    zscore = (spread - spread_mean) / spread_std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"].to_numpy(copy=True)

    n = len(z)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(1, n):
        z_now = z[i]
        z_prev = z[i - 1]
        if np.isnan(z_now) or np.isnan(z_prev):
            continue

        if state == 0:
            if z_now < -umbral_entrada and z_prev >= -umbral_entrada:
                entradas_largo[i] = True
                state = 1
                entry_bar = i
            elif z_now > umbral_entrada and z_prev <= umbral_entrada:
                entradas_corto[i] = True
                state = -1
                entry_bar = i

        elif state == 1:
            bars_held = i - entry_bar
            if abs(z_now) < umbral_salida or bars_held >= hold_max:
                salidas_largo[i] = True
                state = 0
                entry_bar = -1

        elif state == -1:
            bars_held = i - entry_bar
            if abs(z_now) < umbral_salida or bars_held >= hold_max:
                salidas_corto[i] = True
                state = 0
                entry_bar = -1

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto