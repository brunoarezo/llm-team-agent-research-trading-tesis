import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_larga": (50, 200, "int"),
    "ventana_corta": (3, 30, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_larga, ventana_corta, umbral_entrada, umbral_salida, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) + np.log(close_b)

    media_larga = log_spread.rolling(ventana_larga).mean()
    desvio_larga = log_spread.rolling(ventana_larga).std()
    z = (log_spread - media_larga) / desvio_larga

    media_corta = log_spread.rolling(ventana_corta).mean()
    pendiente_corta = media_corta.diff()

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["media_larga"] = media_larga
    out["desvio_larga"] = desvio_larga
    out["z"] = z
    out["media_corta"] = media_corta
    out["pendiente_corta"] = pendiente_corta

    return out


def generate_signals(df_a, df_b, ventana_larga, ventana_corta, umbral_entrada, umbral_salida, max_bars):
    ind = indicators(df_a, df_b, ventana_larga, ventana_corta, umbral_entrada, umbral_salida, max_bars)

    z = ind["z"]
    pendiente = ind["pendiente_corta"]
    pendiente_prev = pendiente.shift(1)

    # La pendiente de la media corta "ha girado": antes no subia (o no bajaba)
    # y en esta barra ya lo hace, usando solo datos hasta la barra actual.
    giro_alza = (pendiente > 0) & (pendiente_prev <= 0)
    giro_baja = (pendiente < 0) & (pendiente_prev >= 0)

    entradas_largo = (z < -umbral_entrada) & giro_alza
    entradas_corto = (z > umbral_entrada) & giro_baja

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    # Nunca pueden coincidir: z no puede ser a la vez menor que -umbral y mayor
    # que +umbral, y giro_alza / giro_baja son mutuamente excluyentes.
    entradas_corto = entradas_corto & ~entradas_largo

    # Conteo de barras desde la ultima entrada, para la salida por tiempo.
    grupo_largo = entradas_largo.cumsum()
    bars_desde_largo = grupo_largo.groupby(grupo_largo).cumcount()
    en_ventana_largo = grupo_largo > 0

    grupo_corto = entradas_corto.cumsum()
    bars_desde_corto = grupo_corto.groupby(grupo_corto).cumcount()
    en_ventana_corto = grupo_corto > 0

    z_abs = z.abs()

    salidas_largo = en_ventana_largo & ((z_abs < umbral_salida) | (bars_desde_largo >= max_bars))
    salidas_corto = en_ventana_corto & ((z_abs < umbral_salida) | (bars_desde_corto >= max_bars))

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad total entre las cuatro series en la misma barra.
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto