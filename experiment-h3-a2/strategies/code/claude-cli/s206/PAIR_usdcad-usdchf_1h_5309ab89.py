import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_anchor": (150, 800, "int"),   # ventana larga de anclaje para normalizar cada pata
    "n_z": (10, 80, "int"),          # ventana del z-score del spread ya normalizado
    "z_in": (1.0, 3.0, "float"),     # umbral de entrada en desviaciones estándar
    "z_out": (0.1, 1.0, "float"),    # umbral de salida por reversión al centro
    "hold_max": (20, 300, "int"),    # barras máximas en posición sin convergencia
}


def indicators(df_a, df_b, n_anchor, n_z, z_in, z_out, hold_max):
    """
    df_a = usdcad, df_b = usdchf.
    Normaliza cada pata con su media/desviación móvil larga (n_anchor) sobre el
    log-precio, calcula el spread como diferencia de normalizados, y luego un
    z-score del spread sobre una ventana más corta (n_z). Todo con rolling
    trailing (sin center=True), por lo que ninguna barra usa datos futuros.
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(window=n_anchor, min_periods=n_anchor).mean()
    std_a = log_a.rolling(window=n_anchor, min_periods=n_anchor).std()
    mean_b = log_b.rolling(window=n_anchor, min_periods=n_anchor).mean()
    std_b = log_b.rolling(window=n_anchor, min_periods=n_anchor).std()

    norm_a = (log_a - mean_a) / std_a
    norm_b = (log_b - mean_b) / std_b

    spread = norm_a - norm_b

    spread_mean = spread.rolling(window=n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(window=n_z, min_periods=n_z).std()

    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["mean_a"] = mean_a
    out["std_a"] = std_a
    out["mean_b"] = mean_b
    out["std_b"] = std_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_anchor, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_anchor, n_z, z_in, z_out, hold_max)
    z_values = ind["zscore"].values
    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    # Máquina de estados causal: en cada barra solo se mira el valor actual
    # de z (y el estado acumulado hasta esa barra), nunca datos futuros.
    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_values[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_in:
                state = 1
                bars_in_trade = 0
                entries_long.iloc[i] = True
            elif zi > z_in:
                state = -1
                bars_in_trade = 0
                entries_short.iloc[i] = True

        elif state == 1:
            bars_in_trade += 1
            if abs(zi) < z_out or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                state = 0
                bars_in_trade = 0

        elif state == -1:
            bars_in_trade += 1
            if abs(zi) < z_out or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                state = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short