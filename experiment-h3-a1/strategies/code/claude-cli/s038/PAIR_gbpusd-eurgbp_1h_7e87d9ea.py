import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversion del spread entre gbpusd y eurgbp invertido (dislocacion del
# componente libra). Ambos instrumentos comparten la libra con signo
# opuesto: gbpusd sube cuando la libra se fortalece, eurgbp baja. Se
# construye un spread sintetico con los retornos logaritmicos acumulados
# de gbpusd y del inverso de eurgbp; cuando ese spread se aleja de su media
# movil (z-score extremo) se opera la reversion.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana para media/desviacion movil del spread
    "z_entrada": (1.0, 3.0, "float"), # umbral de z-score para abrir posicion
    "z_salida": (0.0, 1.5, "float"),  # umbral de z-score para cerrar posicion
    "hold_max": (5, 100, "int"),      # barras maximas en posicion antes de forzar salida
}


def _spread_zscore(df_a, df_b, ventana):
    """Calcula el spread sintetico y su z-score movil, de forma causal."""
    common_index = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(common_index)
    close_b = df_b["close"].reindex(common_index)

    # gbpusd: retorno log directo. eurgbp invertido: -retorno log de eurgbp,
    # porque 1/eurgbp se mueve en la misma direccion que la fortaleza de la libra.
    log_ret_a = np.log(close_a).diff()
    log_ret_b_inv = -np.log(close_b).diff()

    # Spread acumulado (camina como un residuo de la relacion triangular).
    spread = (log_ret_a - log_ret_b_inv).cumsum()

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=common_index)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b_inv"] = log_ret_b_inv
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    return _spread_zscore(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = _spread_zscore(df_a, df_b, ventana)
    idx = ind.index
    z = ind["zscore"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    z_values = z.to_numpy()

    for i in range(len(idx)):
        zi = z_values[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if zi > -z_salida or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if zi < z_salida or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto