import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "umbral_z": (0.5, 3.5, "float"),
    "hold_max": (3, 40, "int"),
    "vol_filter_window": (50, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_filter_window):
    """
    df_a = xauusd (oro), df_b = xagusd (plata).

    Construye el spread como diferencia de retornos logarítmicos acumulados
    normalizados cada uno por su propia volatilidad de retornos en la misma
    ventana corta (estacionario por construcción, no un cociente de niveles).

    spread = norm_retorno(plata) - norm_retorno(oro)

    Un spread muy positivo => plata sobre-reaccionó frente al oro.
    Un spread muy negativo => plata infra-reaccionó frente al oro.
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    # retorno logarítmico acumulado sobre 'ventana' barras (solo pasado)
    cumret_a = log_a - log_a.shift(ventana)
    cumret_b = log_b - log_b.shift(ventana)

    # volatilidad de los retornos en la misma ventana (causal, rolling estándar)
    std_a = ret_a.rolling(ventana).std()
    std_b = ret_b.rolling(ventana).std()

    std_a_safe = std_a.replace(0, np.nan)
    std_b_safe = std_b.replace(0, np.nan)

    norm_a = cumret_a / std_a_safe
    norm_b = cumret_b / std_b_safe

    spread = norm_b - norm_a

    # filtro de actividad especulativa: std_b por encima de su mediana de
    # 'vol_filter_window' barras (ventana móvil causal, sin centrar)
    vol_median_b = std_b.rolling(vol_filter_window).median()
    vol_filter = std_b > vol_median_b

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "cumret_a": cumret_a,
            "cumret_b": cumret_b,
            "std_a": std_a,
            "std_b": std_b,
            "norm_a": norm_a,
            "norm_b": norm_b,
            "spread": spread,
            "vol_median_b": vol_median_b,
            "vol_filter": vol_filter,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, vol_filter_window):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_filter_window)

    spread = ind["spread"].values
    vol_filter = ind["vol_filter"].values
    idx = ind.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # "largo el spread" = comprar A (oro) y vender B (plata):
    #   se activa cuando el spread (plata-oro normalizado) supera +umbral_z,
    #   es decir la plata está sobre-reaccionada y se espera que revierta
    #   cayendo frente al oro.
    # "corto el spread" = vender A (oro) y comprar B (plata):
    #   se activa cuando el spread cae por debajo de -umbral_z, es decir la
    #   plata está infra-reaccionada y se espera que se recupere frente al oro.
    #
    # Salida: cuando el spread cruza el cero (converge) o tras hold_max barras.

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        z = spread[i]
        active = vol_filter[i]

        if position == 0:
            if not np.isnan(z) and bool(active):
                if z > umbral_z:
                    entradas_largo[i] = True
                    position = 1
                    bars_held = 0
                elif z < -umbral_z:
                    entradas_corto[i] = True
                    position = -1
                    bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if np.isnan(z) or z <= 0.0 or bars_held >= hold_max:
                    salidas_largo[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if np.isnan(z) or z >= 0.0 or bars_held >= hold_max:
                    salidas_corto[i] = True
                    position = 0
                    bars_held = 0

    return (
        pd.Series(entradas_largo, index=idx, name="entradas_largo"),
        pd.Series(salidas_largo, index=idx, name="salidas_largo"),
        pd.Series(entradas_corto, index=idx, name="entradas_corto"),
        pd.Series(salidas_corto, index=idx, name="salidas_corto"),
    )