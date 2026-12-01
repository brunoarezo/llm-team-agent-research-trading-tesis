import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread NDX vs SP500 normalizado por volatilidad relativa (1h)
# ---------------------------------------------------------------------------
# Idea: en vez de comparar el spread en puntos/precio, se comparan retornos
# acumulados de "ventana" barras, cada uno normalizado por su propia
# volatilidad realizada (retorno estandarizado tipo t-stat). La señal solo
# dispara cuando la dislocación entre ambos índices es grande en UNIDADES DE
# RIESGO (umbral_k) y ninguna de las dos patas domina el riesgo del par
# (filtro de ratio de volatilidades realizadas alrededor de 1).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (10, 100, "int"),       # nº de barras para retorno acumulado y volatilidad realizada
    "umbral_k": (0.4, 3.0, "float"),   # dislocación mínima, en unidades de sigma, para entrar
    "ratio_max": (1.1, 3.0, "float"),  # banda simétrica [1/ratio_max, ratio_max] de vol relativa admitida
    "hold_max": (5, 60, "int"),        # nº máximo de barras en posición antes de forzar la salida
}


def _retornos_normalizados(df_a, df_b, ventana):
    """Construye, de forma causal, los retornos acumulados estandarizados
    por su propia volatilidad realizada para cada pata, y el spread d."""

    close_a = df_a["close"]
    # alinear la pata b al índice de la pata a; ffill solo usa datos pasados
    close_b = df_b["close"].reindex(close_a.index).ffill()

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    # retorno log acumulado de las últimas "ventana" barras (barras cerradas)
    cum_ret_a = log_a - log_a.shift(ventana)
    cum_ret_b = log_b - log_b.shift(ventana)

    # volatilidad realizada (desviación típica de retornos por barra) sobre "ventana" barras
    sigma_a = ret_a.rolling(ventana).std()
    sigma_b = ret_b.rolling(ventana).std()

    escala_a = (sigma_a * np.sqrt(float(ventana))).replace(0.0, np.nan)
    escala_b = (sigma_b * np.sqrt(float(ventana))).replace(0.0, np.nan)

    r_a = cum_ret_a / escala_a
    r_b = cum_ret_b / escala_b

    d = r_a - r_b

    sigma_b_safe = sigma_b.replace(0.0, np.nan)
    vol_ratio = sigma_a / sigma_b_safe

    return r_a, r_b, d, sigma_a, sigma_b, vol_ratio


def indicators(df_a, df_b, ventana, umbral_k, ratio_max, hold_max):
    r_a, r_b, d, sigma_a, sigma_b, vol_ratio = _retornos_normalizados(df_a, df_b, ventana)

    return pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "d": d,
            "sigma_a": sigma_a,
            "sigma_b": sigma_b,
            "vol_ratio": vol_ratio,
        },
        index=df_a.index,
    )


def generate_signals(df_a, df_b, ventana, umbral_k, ratio_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_k, ratio_max, hold_max)

    d = ind["d"].to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()

    ratio_min = 1.0 / ratio_max

    n = len(d)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        di = d[i]
        vi = vol_ratio[i]

        di_valida = not np.isnan(di)
        filtro_vol_ok = (not np.isnan(vi)) and (ratio_min <= vi <= ratio_max)

        if position == 0:
            if di_valida and filtro_vol_ok:
                if di < -umbral_k:
                    entradas_largo.iat[i] = True
                    position = 1
                    bars_in_pos = 0
                elif di > umbral_k:
                    entradas_corto.iat[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1

            if position == 1:
                cruce_cero = di_valida and (di >= 0.0)
                tiempo_agotado = bars_in_pos >= hold_max
                if cruce_cero or tiempo_agotado:
                    salidas_largo.iat[i] = True
                    position = 0
                    bars_in_pos = 0
            else:  # position == -1
                cruce_cero = di_valida and (di <= 0.0)
                tiempo_agotado = bars_in_pos >= hold_max
                if cruce_cero or tiempo_agotado:
                    salidas_corto.iat[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto