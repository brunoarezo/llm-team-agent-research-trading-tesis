import numpy as np
import pandas as pd

# Estrategia de reversión a la media sobre el spread eurusd-usdchf.
# El cociente ratio = close_eurusd / close_usdchf funciona como proxy de una
# posición larga en eurchf. El SNB ancla estructuralmente ese cruce, así que
# desviaciones extremas del ratio respecto a su media móvil tienden a
# revertir. Se exige además que la dispersión reciente (desv. estándar
# móvil) esté por encima de su propia mediana histórica, para evitar operar
# cuando el residuo es demasiado pequeño frente al coste de doble spread.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # ventana de la media/desv. móvil del ratio
    "entry_z": (1.0, 3.0, "float"),     # umbral de z-score para abrir posición
    "exit_z": (0.1, 1.5, "float"),      # umbral de z-score para cerrar por reversión
    "hold_max": (24, 500, "int"),       # barras máximas en posición antes de forzar salida
    "disp_window": (100, 1000, "int"),  # ventana para la mediana histórica de dispersión
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_window):
    """
    Devuelve los valores continuos intermedios usados por la estrategia:
    el cociente eurusd/usdchf, su media y desviación móviles, el z-score,
    y la mediana móvil de la propia desviación (filtro de dispersión).
    Todo se calcula con ventanas móviles hacia atrás (rolling estándar,
    sin center=True), por lo que ninguna barra usa información futura.
    """
    ratio = df_a["close"] / df_b["close"]

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    sd = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / sd

    disp_mediana = sd.rolling(window=disp_window, min_periods=disp_window).median()

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "sd": sd,
            "z": z,
            "disp_mediana": disp_mediana,
        },
        index=ratio.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_window):
    """
    Largo del spread (comprar eurusd, vender usdchf) cuando z < -entry_z y la
    dispersión reciente supera su mediana histórica.
    Corto del spread (vender eurusd, comprar usdchf) en el caso simétrico.
    Se cierra la posición cuando |z| < exit_z (reversión a la media) o al
    cumplirse hold_max barras desde la entrada, lo que ocurra antes.
    El estado de posición se recorre secuencialmente bar a bar usando solo
    información disponible hasta la barra actual, sin adelantar datos.
    """
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_window)

    z = ind["z"]
    sd = ind["sd"]
    disp_mediana = ind["disp_mediana"]
    filtro_dispersion = sd > disp_mediana  # NaN en alguno de los dos -> False

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_dispersion.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        valido = bool(filtro_vals[i])

        if posicion == 0:
            if valido and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            reversion = abs(zi) < exit_z
            tiempo_agotado = barras_en_pos >= hold_max

            if posicion == 1 and (reversion or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (reversion or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto