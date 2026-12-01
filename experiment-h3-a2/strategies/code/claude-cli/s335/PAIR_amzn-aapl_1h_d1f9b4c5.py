import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
}


def _zscore(df_a, df_b, ventana):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desvio
    return spread, media, desvio, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    spread, media, desvio, z = _zscore(df_a, df_b, ventana)
    z_prev = z.shift(1)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desvio_spread"] = desvio
    out["z"] = z
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    spread, media, desvio, z = _zscore(df_a, df_b, ventana)
    z_prev = z.shift(1)

    valido = z.notna() & z_prev.notna()

    # Entrada largo: spread barato y la dislocación ya deja de ampliarse
    # (z sube respecto a la barra previa, es decir z > z_prev, mientras sigue por debajo del umbral)
    entradas_largo = valido & (z < -umbral_entrada) & (z_prev < z)

    # Entrada corto: spread caro y la dislocación ya deja de ampliarse
    # (z baja respecto a la barra previa, es decir z < z_prev, mientras sigue por encima del umbral)
    entradas_corto = valido & (z > umbral_entrada) & (z_prev > z)

    # Asegurar exclusividad (no debería solaparse por construcción, pero se fuerza)
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    # Salidas: vuelta a la media o ruptura estructural (stop)
    salidas_largo = valido & ((z >= -umbral_salida) | (z < -umbral_stop))
    salidas_corto = valido & ((z <= umbral_salida) | (z > umbral_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto