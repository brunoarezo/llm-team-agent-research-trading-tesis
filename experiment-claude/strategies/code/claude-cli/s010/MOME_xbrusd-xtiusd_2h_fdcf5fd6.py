import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_lenta": (100, 380, "int"),
    "ventana_rapida": (20, 100, "int"),
    "umbral_mom": (0.0, 1.5, "float"),
}


def indicators(df_a, df_b, ventana_lenta, ventana_rapida, umbral_mom):
    ventana_lenta = int(ventana_lenta)
    ventana_rapida = int(ventana_rapida)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)

    # Variación del spread en ventana_lenta barras (~20 días en 2h): sin shift negativo,
    # compara el valor actual contra el de ventana_lenta barras atrás.
    mom = spread - spread.shift(ventana_lenta)

    ma_lenta = spread.rolling(ventana_lenta).mean()
    ma_rapida = spread.rolling(ventana_rapida).mean()

    std_lenta = spread.rolling(ventana_lenta).std()
    std_lenta_safe = std_lenta.replace(0.0, np.nan)
    mom_z = mom / std_lenta_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "mom": mom,
            "mom_z": mom_z,
            "ma_lenta": ma_lenta,
            "ma_rapida": ma_rapida,
            "std_lenta": std_lenta,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_lenta, ventana_rapida, umbral_mom):
    ind = indicators(df_a, df_b, ventana_lenta, ventana_rapida, umbral_mom)

    spread = ind["spread"]
    mom = ind["mom"]
    mom_z = ind["mom_z"]
    ma_lenta = ind["ma_lenta"]
    ma_rapida = ind["ma_rapida"]

    # Spread "barato" y ganando fuerza relativa -> largo el spread (comprar A, vender B)
    entradas_largo_raw = (mom_z > umbral_mom) & (spread > ma_lenta)
    salidas_largo_raw = (mom < 0) | (spread < ma_rapida)

    # Espejo simétrico: spread "caro" y perdiendo fuerza relativa -> corto el spread
    entradas_corto_raw = (mom_z < -umbral_mom) & (spread < ma_lenta)
    salidas_corto_raw = (mom > 0) | (spread > ma_rapida)

    entradas_largo_raw = entradas_largo_raw.fillna(False)
    salidas_largo_raw = salidas_largo_raw.fillna(False)
    entradas_corto_raw = entradas_corto_raw.fillna(False)
    salidas_corto_raw = salidas_corto_raw.fillna(False)

    # Prioridad estricta para garantizar exclusividad total entre las 4 series:
    # entrada largo > salida largo > entrada corto > salida corto
    entradas_largo = entradas_largo_raw
    salidas_largo = salidas_largo_raw & ~entradas_largo
    entradas_corto = entradas_corto_raw & ~entradas_largo & ~salidas_largo
    salidas_corto = salidas_corto_raw & ~entradas_largo & ~salidas_largo & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto