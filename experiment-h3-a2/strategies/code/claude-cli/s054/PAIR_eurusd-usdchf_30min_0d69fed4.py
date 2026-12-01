import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "umbral_stop": (2.0, 4.5, "float"),
    "barras_novedad": (3, 15, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_novedad):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    sd_a = log_a.rolling(window=ventana, min_periods=ventana).std()
    media_b = log_b.rolling(window=ventana, min_periods=ventana).mean()
    sd_b = log_b.rolling(window=ventana, min_periods=ventana).std()

    z1 = (log_a - media_a) / sd_a
    z2 = (log_b - media_b) / sd_b

    d = z1 + z2

    d_hace_n = d.shift(barras_novedad)
    dislocacion_nueva = d_hace_n.abs() < umbral_salida

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z1"] = z1
    out["z2"] = z2
    out["d"] = d
    out["d_hace_n"] = d_hace_n
    out["dislocacion_nueva"] = dislocacion_nueva

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_novedad):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_novedad)
    d = ind["d"]
    d_prev = d.shift(1)
    dislocacion_nueva = ind["dislocacion_nueva"].fillna(False)

    d_valido = d.notna()
    d_prev_valido = d_prev.notna()

    # SPREAD BARATO -> largo (comprar A / vender B): d < -umbral_entrada, dislocación reciente
    entradas_largo = (d < -umbral_entrada) & dislocacion_nueva & d_valido

    # SPREAD CARO -> corto (vender A / comprar B): d > +umbral_entrada, dislocación reciente
    entradas_corto = (d > umbral_entrada) & dislocacion_nueva & d_valido

    # Evitar solape: si ambas condiciones coincidieran (no debería, pero por seguridad), se descartan.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    # Salidas por cruce de cero: signo actual distinto del signo anterior (o toque de cero)
    cruce_cero = d_valido & d_prev_valido & (
        (d_prev > 0) & (d <= 0) | (d_prev < 0) & (d >= 0)
    )

    # Salida por stop: |d| alcanza o supera el umbral de stop
    stop = d_valido & (d.abs() >= umbral_stop)

    salidas_largo = cruce_cero | stop
    salidas_corto = cruce_cero | stop

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto