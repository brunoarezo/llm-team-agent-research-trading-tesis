import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "entrada_z": (1.0, 3.0, "float"),
    "salida_z": (0.0, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, entrada_z, salida_z):
    # df_a = gbpusd, df_b = eurusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_spread - media) / desv

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
        },
        index=log_spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z):
    ind = indicators(df_a, df_b, ventana, entrada_z, salida_z)
    z = ind["zscore"]

    barato = z < -entrada_z
    caro = z > entrada_z

    barato_prev = barato.shift(1).fillna(False)
    caro_prev = caro.shift(1).fillna(False)

    # Entrada: cruce hacia la zona barata/cara (la barra previa no cumplía)
    entradas_largo = barato & ~barato_prev
    entradas_corto_raw = caro & ~caro_prev

    # Salida: el spread regresa a una banda estrecha alrededor de la media,
    # cuyo ancho fija salida_z. Se dispara al cruzar esa banda.
    zona_salida_largo = z >= -salida_z
    zona_salida_corto = z <= salida_z

    zona_salida_largo_prev = zona_salida_largo.shift(1).fillna(False)
    zona_salida_corto_prev = zona_salida_corto.shift(1).fillna(False)

    salidas_largo_raw = zona_salida_largo & ~zona_salida_largo_prev
    salidas_corto_raw = zona_salida_corto & ~zona_salida_corto_prev

    # Se fuerza exclusividad mutua entre las cuatro series por prioridad:
    # entrada largo > entrada corto > salida largo > salida corto.
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto_raw & ~entradas_largo
    salidas_largo = salidas_largo_raw & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto_raw & ~entradas_largo & ~entradas_corto & ~salidas_largo

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto