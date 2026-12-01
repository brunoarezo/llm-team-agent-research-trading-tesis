import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_larga": (100, 800, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_stop": (2.5, 5.0, "float"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"] / df_b["close"])


def indicators(df_a, df_b, n_larga, k_entrada, k_stop):
    log_ratio = _log_ratio(df_a, df_b)

    media_larga = log_ratio.rolling(window=n_larga, min_periods=n_larga).mean()
    std_larga = log_ratio.rolling(window=n_larga, min_periods=n_larga).std()

    z_largo = (log_ratio - media_larga) / std_larga

    delta = log_ratio - log_ratio.shift(1)

    banda_superior = media_larga + k_entrada * std_larga
    banda_inferior = media_larga - k_entrada * std_larga
    banda_stop_superior = media_larga + k_stop * std_larga
    banda_stop_inferior = media_larga - k_stop * std_larga

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media_larga"] = media_larga
    out["std_larga"] = std_larga
    out["z_largo"] = z_largo
    out["delta"] = delta
    out["banda_superior"] = banda_superior
    out["banda_inferior"] = banda_inferior
    out["banda_stop_superior"] = banda_stop_superior
    out["banda_stop_inferior"] = banda_stop_inferior

    return out


def generate_signals(df_a, df_b, n_larga, k_entrada, k_stop):
    ind = indicators(df_a, df_b, n_larga, k_entrada, k_stop)

    log_ratio = ind["log_ratio"]
    media_larga = ind["media_larga"]
    delta = ind["delta"]

    valido = media_larga.notna() & ind["std_larga"].notna() & (ind["std_larga"] > 0)

    giro_arriba = delta > 0
    giro_abajo = delta < 0

    # --- Entradas: desvío extremo respecto a la media de horizonte largo,
    #     exigiendo que el desvío ya se esté cerrando (condición de giro).
    entradas_largo_raw = valido & (log_ratio < ind["banda_inferior"]) & giro_arriba
    entradas_corto_raw = valido & (log_ratio > ind["banda_superior"]) & giro_abajo

    # --- Salidas por reversión: el log-cociente vuelve a cruzar la media larga.
    cruce_arriba = (log_ratio.shift(1) <= media_larga.shift(1)) & (log_ratio > media_larga)
    cruce_abajo = (log_ratio.shift(1) >= media_larga.shift(1)) & (log_ratio < media_larga)

    # --- Salidas por stop: el desvío se amplía más allá de k_stop desviaciones
    #     mientras sigue abriéndose (no giro), cortando la deriva no estacionaria.
    stop_largo_raw = valido & (log_ratio < ind["banda_stop_inferior"]) & ~giro_arriba
    stop_corto_raw = valido & (log_ratio > ind["banda_stop_superior"]) & ~giro_abajo

    salidas_largo_raw = (cruce_arriba.fillna(False)) | stop_largo_raw.fillna(False)
    salidas_corto_raw = (cruce_abajo.fillna(False)) | stop_corto_raw.fillna(False)

    entradas_largo_raw = entradas_largo_raw.fillna(False)
    entradas_corto_raw = entradas_corto_raw.fillna(False)

    # --- Se fuerza exclusividad mutua entre las cuatro series por construcción,
    #     con prioridad: entrada larga > entrada corta > salida larga > salida corta.
    entradas_largo = entradas_largo_raw
    entradas_corto = entradas_corto_raw & ~entradas_largo
    salidas_largo = salidas_largo_raw & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto_raw & ~entradas_largo & ~entradas_corto & ~salidas_largo

    entradas_largo = entradas_largo.astype(bool)
    salidas_largo = salidas_largo.astype(bool)
    entradas_corto = entradas_corto.astype(bool)
    salidas_corto = salidas_corto.astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto