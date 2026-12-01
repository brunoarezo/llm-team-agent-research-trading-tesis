import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Reversión de spread usdcad-audusd invertido por z-score con filtro de calma
# Instrumentos: df_a = usdcad, df_b = audusd  (marco de 2h, barras cerradas)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # lookback de media/desv del log-spread
    "umbral_entrada": (1.0, 3.0, "float"),   # z-score que dispara la entrada
    "umbral_salida": (0.1, 1.5, "float"),    # |z| por debajo del cual se cierra
    "calma_n": (5, 50, "int"),          # ventana del rango relativo de calma
    "hold_max": (10, 300, "int"),       # barras máximas en posición
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, calma_n, hold_max):
    """
    df_a = usdcad, df_b = audusd. Devuelve los valores continuos intermedios
    usados para construir las señales, todos calculados solo con información
    de la barra actual y anteriores (rolling causal, sin center ni shift negativo).
    """
    idx = df_a.index

    # Serie sintética cadusd = 1/usdcad, y log-spread contra audusd
    cadusd = 1.0 / df_a["close"]
    log_cadusd = np.log(cadusd)
    log_audusd = np.log(df_b["close"])
    spread = log_cadusd - log_audusd

    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    # Filtro de calma: rango relativo medio de ambas patas
    range_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    range_b = (df_b["high"] - df_b["low"]) / df_b["close"]
    avg_range = (range_a + range_b) / 2.0

    range_calma = avg_range.rolling(calma_n, min_periods=calma_n).mean()
    range_median_250 = range_calma.rolling(250, min_periods=250).median()
    calma_ok = range_calma < range_median_250

    out = pd.DataFrame(index=idx)
    out["cadusd"] = cadusd
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["avg_range"] = avg_range
    out["range_calma"] = range_calma
    out["range_median_250"] = range_median_250
    out["calma_ok"] = calma_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, calma_n, hold_max):
    """
    Señales de PAR: largo = largo el spread (comprar cadusd sintético / vender
    audusd), corto = lo contrario. Se simula una máquina de estados de una sola
    posición a la vez para poder aplicar la salida por tiempo (hold_max), que
    depende de la barra en que se abrió la posición.
    """
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, calma_n, hold_max)
    idx = ind.index
    z_vals = ind["zscore"].values
    calma_vals = ind["calma_ok"].values
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        ci = calma_vals[i]
        calma_i = bool(ci) if not pd.isna(ci) else False

        if state == 0:
            if calma_i and zi < -umbral_entrada:
                state = 1
                entry_i = i
                entries_long[i] = True
            elif calma_i and zi > umbral_entrada:
                state = -1
                entry_i = i
                entries_short[i] = True
        elif state == 1:
            bars_held = i - entry_i
            if abs(zi) < umbral_salida or bars_held >= hold_max:
                exits_long[i] = True
                state = 0
                entry_i = -1
        elif state == -1:
            bars_held = i - entry_i
            if abs(zi) < umbral_salida or bars_held >= hold_max:
                exits_short[i] = True
                state = 0
                entry_i = -1

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto