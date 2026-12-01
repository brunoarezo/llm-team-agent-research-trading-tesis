import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 400, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "confirm_barras": (2, 10, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, confirm_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) + np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sd = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / sd

    minimo_reciente = spread.rolling(window=confirm_barras, min_periods=confirm_barras).min()
    maximo_reciente = spread.rolling(window=confirm_barras, min_periods=confirm_barras).max()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    out["minimo_reciente"] = minimo_reciente
    out["maximo_reciente"] = maximo_reciente

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, confirm_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, confirm_barras)

    spread = ind["spread"]
    z = ind["z"]

    z_prev = z.shift(1)
    minimo_prev = ind["minimo_reciente"].shift(1)
    maximo_prev = ind["maximo_reciente"].shift(1)
    spread_prev = spread.shift(1)

    valido = z.notna() & z_prev.notna() & minimo_prev.notna() & maximo_prev.notna()

    # Spread barato: z muy negativo y ya no hace nuevo mínimo (estabilización confirmada
    # con la barra anterior ya cerrada frente al mínimo de las confirm_barras previas a ella)
    estabiliza_abajo = spread_prev > minimo_prev
    entradas_largo = valido & (z_prev < -umbral_z) & estabiliza_abajo

    # Spread caro: z muy positivo y ya no hace nuevo máximo
    estabiliza_arriba = spread_prev < maximo_prev
    entradas_corto = valido & (z_prev > umbral_z) & estabiliza_arriba

    # Exclusión mutua explícita (por construcción no deberían solaparse, se fuerza por seguridad)
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    # Salidas: reversión hacia la media o ruptura de régimen (stop)
    salidas_largo = valido & ((z_prev > -umbral_salida) | (z_prev < -umbral_stop))
    salidas_corto = valido & ((z_prev < umbral_salida) | (z_prev > umbral_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto