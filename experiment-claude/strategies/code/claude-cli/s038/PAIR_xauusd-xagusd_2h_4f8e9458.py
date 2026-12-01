import numpy as np
import pandas as pd

# La estrategia opera el log-ratio oro/plata como un par: se compra el spread
# (largo XAUUSD / corto XAGUSD) cuando la plata se ha disparado demasiado
# rápido frente al oro y el ratio queda "barato" respecto a su propia media
# móvil, y se vende el spread en el caso simétrico. El filtro de impulso
# exige que la mayor parte del desvío se haya formado en las últimas
# `ventana_impulso` barras, para descartar derivas lentas de largo plazo.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),          # ventana de la media/desv. móvil del log-ratio
    "umbral_z": (1.0, 3.0, "float"),      # |z| a partir del cual se considera "spread desviado"
    "ventana_impulso": (2, 20, "int"),    # J barras: horizonte para juzgar si el movimiento fue rápido
    "max_barras": (5, 80, "int"),         # M barras máximas en posición
    "stop_z": (2.0, 5.0, "float"),        # |z| de stop (debe ir más allá del umbral de entrada)
}


def indicators(df_a, df_b, ventana, umbral_z, ventana_impulso, max_barras, stop_z):
    """
    df_a = xauusd, df_b = xagusd.
    Devuelve el log-ratio, su media/desviación móviles causales, el z-score,
    el z-score de hace J barras (para medir la velocidad del desvío) y la
    fracción que ese desvío ya tenía J barras atrás (impulso reciente si es baja).
    """
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / sigma

    z_prev_impulso = zscore.shift(ventana_impulso)

    with np.errstate(divide="ignore", invalid="ignore"):
        fraccion_previa = z_prev_impulso.abs() / zscore.abs()

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["z_prev_impulso"] = z_prev_impulso
    out["fraccion_previa"] = fraccion_previa
    out["umbral_sup"] = float(umbral_z)
    out["umbral_inf"] = -float(umbral_z)
    out["stop_sup"] = float(stop_z)
    out["stop_inf"] = -float(stop_z)
    out["max_barras"] = float(max_barras)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_impulso, max_barras, stop_z):
    ind = indicators(df_a, df_b, ventana, umbral_z, ventana_impulso, max_barras, stop_z)
    idx = ind.index

    z = ind["zscore"].to_numpy()
    frac = ind["fraccion_previa"].to_numpy()
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        exit_l = exit_c = enter_l = enter_c = False

        if posicion == 1:
            barras_en_posicion += 1
            if zi >= 0.0 or zi <= -stop_z or barras_en_posicion >= max_barras:
                exit_l = True
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= 0.0 or zi >= stop_z or barras_en_posicion >= max_barras:
                exit_c = True

        if posicion == 0 and not exit_l and not exit_c:
            fi = frac[i]
            impulso_rapido = (not np.isnan(fi)) and (fi < 0.5)
            if impulso_rapido and zi < -umbral_z:
                enter_l = True
            elif impulso_rapido and zi > umbral_z:
                enter_c = True

        entradas_largo[i] = enter_l
        salidas_largo[i] = exit_l
        entradas_corto[i] = enter_c
        salidas_corto[i] = exit_c

        if exit_l or exit_c:
            posicion = 0
            barras_en_posicion = 0
        elif enter_l:
            posicion = 1
            barras_en_posicion = 0
        elif enter_c:
            posicion = -1
            barras_en_posicion = 0

    return (
        pd.Series(entradas_largo, index=idx, name="entradas_largo"),
        pd.Series(salidas_largo, index=idx, name="salidas_largo"),
        pd.Series(entradas_corto, index=idx, name="entradas_corto"),
        pd.Series(salidas_corto, index=idx, name="salidas_corto"),
    )