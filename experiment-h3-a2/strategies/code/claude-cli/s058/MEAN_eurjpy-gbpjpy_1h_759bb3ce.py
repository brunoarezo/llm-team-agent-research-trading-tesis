import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "k_exit": (0.1, 1.0, "float"),
    "k_stop": (3.0, 6.0, "float"),
    "max_bars": (5, 100, "int"),
}

# Filtro de barra de expansión extrema (fijo, forma parte del razonamiento
# de la idea: "rango menor que 3x el rango medio de las últimas N barras").
_RANGO_MAX_MULT = 3.0


def indicators(df_a, df_b, ventana, umbral_z, k_exit, k_stop, max_bars):
    """
    Valores continuos intermedios de la estrategia:
      - spread: log(A) - log(B)
      - media / std: estadísticos móviles del spread sobre 'ventana' barras
      - z: z-score del spread
      - ratio_rango_a / ratio_rango_b: rango de la barra actual de cada pata
        dividido por su rango medio móvil (para el filtro anti-salto)
    Todo se calcula únicamente con información disponible hasta la barra
    actual (rolling causal, sin center=True ni shift negativo).
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / std

    rango_a = df_a["high"] - df_a["low"]
    rango_b = df_b["high"] - df_b["low"]
    rango_prom_a = rango_a.rolling(window=ventana, min_periods=ventana).mean()
    rango_prom_b = rango_b.rolling(window=ventana, min_periods=ventana).mean()

    ratio_rango_a = rango_a / rango_prom_a
    ratio_rango_b = rango_b / rango_prom_b

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["ratio_rango_a"] = ratio_rango_a
    out["ratio_rango_b"] = ratio_rango_b
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, k_exit, k_stop, max_bars):
    """
    Largo del spread  = comprar A (eurjpy), vender B (gbpjpy)  -> z muy negativo
    Corto del spread   = vender A (eurjpy), comprar B (gbpjpy) -> z muy positivo

    Salida por reversión (|z| < k_exit), por tiempo (max_bars en la operación)
    o por stop (la relación se rompe: |z| > k_stop). Se recorre barra a barra
    manteniendo el estado de la posición para poder aplicar el criterio de
    tiempo máximo en trade sin usar información futura.
    """
    ind = indicators(df_a, df_b, ventana, umbral_z, k_exit, k_stop, max_bars)

    idx = df_a.index
    n = len(idx)

    z = ind["z"].to_numpy()
    ratio_a = ind["ratio_rango_a"].to_numpy()
    ratio_b = ind["ratio_rango_b"].to_numpy()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        rai = ratio_a[i]
        rbi = ratio_b[i]
        filtro_ok = (
            not np.isnan(rai)
            and not np.isnan(rbi)
            and rai < _RANGO_MAX_MULT
            and rbi < _RANGO_MAX_MULT
        )

        if pos == 0:
            if filtro_ok and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                pos = 1
                bars_in_trade = 0
            elif filtro_ok and zi > umbral_z:
                entradas_corto.iloc[i] = True
                pos = -1
                bars_in_trade = 0

        elif pos == 1:
            bars_in_trade += 1
            if abs(zi) < k_exit or zi < -k_stop or bars_in_trade >= max_bars:
                salidas_largo.iloc[i] = True
                pos = 0
                bars_in_trade = 0

        elif pos == -1:
            bars_in_trade += 1
            if abs(zi) < k_exit or zi > k_stop or bars_in_trade >= max_bars:
                salidas_corto.iloc[i] = True
                pos = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto