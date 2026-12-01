import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 100, "int"),
    "asia_start": (0, 23, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, asia_start):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()

    # z-score de decisión: desplazado una barra para no usar información
    # de la barra actual (nada de lookahead).
    z_raw = (spread - media) / sigma
    z = z_raw.shift(1)

    hour = pd.Series(df_a.index.hour, index=df_a.index)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "hour": hour,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, asia_start):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, asia_start)
    z = ind["z"]
    hour = ind["hour"]

    asia_start_int = int(asia_start) % 24
    window_hours = set((asia_start_int + i) % 24 for i in range(6))
    in_window = hour.isin(window_hours)

    valid = z.notna()

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()
    win_vals = in_window.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for t in range(n):
        if not valid_vals[t]:
            continue

        zt = z_vals[t]

        if position == 0:
            if win_vals[t] and zt < -umbral_z:
                entradas_largo[t] = True
                position = 1
                bars_held = 0
            elif win_vals[t] and zt > umbral_z:
                entradas_corto[t] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(zt) < umbral_salida or bars_held >= hold_max:
                salidas_largo[t] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zt) < umbral_salida or bars_held >= hold_max:
                salidas_corto[t] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto