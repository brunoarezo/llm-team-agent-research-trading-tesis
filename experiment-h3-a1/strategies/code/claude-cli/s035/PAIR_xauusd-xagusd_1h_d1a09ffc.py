import pandas as pd
import numpy as np
import math

# Estrategia de par: spread oro-plata (reversion tras desincronizacion en
# la ventana asiatica). Convencion de instrumentos:
#   df_a -> xauusd (oro)
#   df_b -> xagusd (plata)
#
# s_t = log(close_xagusd) - log(close_xauusd)  (residuo del ratio plata/oro)
#
# "Largo" (contrato) = comprar A (xauusd) y vender B (xagusd)  -> equivale a
#   apostar a que s_t BAJA, es decir a "spread caro" (z alto).
# "Corto" (contrato) = vender A (xauusd) y comprar B (xagusd)  -> equivale a
#   apostar a que s_t SUBE, es decir a "spread barato" (z bajo).

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # N barras para media/desv del spread
    "z_entrada": (1.0, 3.0, "float"),   # umbral de entrada por dislocacion
    "z_salida": (0.1, 1.5, "float"),    # umbral de salida por reversion
    "z_stop": (2.5, 6.0, "float"),      # umbral de stop por repreciacion real
}

ASIAN_START_HOUR = 22   # 22:00 hora de Londres, inicio ventana de baja liquidez
ASIAN_END_HOUR = 6      # 06:00 hora de Londres, fin ventana de baja liquidez
LONDON_OPEN_HOUR = 8    # ~08:00 hora de Londres, apertura de la sesion


def _calcular_spread(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_b - log_a
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()
    sigma_segura = sigma.replace(0.0, np.nan)
    z = (s - media) / sigma_segura
    return s, media, sigma, z


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    s, media, sigma, z = _calcular_spread(df_a, df_b, ventana)

    hora = df_a.index.hour
    ventana_asiatica = pd.Series(
        (hora >= ASIAN_START_HOUR) | (hora < ASIAN_END_HOUR),
        index=df_a.index,
    )
    cierre_londres = pd.Series(hora == LONDON_OPEN_HOUR, index=df_a.index)

    z_anterior = z.shift(1)
    agotamiento = z.abs() < z_anterior.abs()

    # Orden garantizado entre umbrales, cualquiera sea la combinacion
    # muestreada en PARAM_SPACE: salida < entrada < stop.
    z_salida_efectivo = min(z_salida, z_entrada * 0.99)
    z_stop_efectivo = max(z_stop, z_entrada * 1.01)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = sigma
    out["z"] = z
    out["z_anterior"] = z_anterior
    out["ventana_asiatica"] = ventana_asiatica
    out["cierre_londres"] = cierre_londres
    out["agotamiento"] = agotamiento
    out["z_salida_efectivo"] = z_salida_efectivo
    out["z_stop_efectivo"] = z_stop_efectivo
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop)

    z = ind["z"]
    asiatica = ind["ventana_asiatica"]
    forzado = ind["cierre_londres"]
    agotamiento = ind["agotamiento"]

    z_salida_efectivo = min(z_salida, z_entrada * 0.99)
    z_stop_efectivo = max(z_stop, z_entrada * 1.01)

    lado_alto = z >= 0    # zona relevante para posiciones "largo" (spread caro)
    lado_bajo = z < 0     # zona relevante para posiciones "corto" (spread barato)

    # SPREAD CARO -> "Largo" contrato (largo xauusd, corto xagusd)
    entradas_largo = (
        (z >= z_entrada)
        & (z < z_stop_efectivo)
        & agotamiento
        & asiatica
    ).fillna(False)

    # SPREAD BARATO -> "Corto" contrato (largo xagusd, corto xauusd)
    entradas_corto = (
        (z <= -z_entrada)
        & (z > -z_stop_efectivo)
        & agotamiento
        & asiatica
    ).fillna(False)

    salidas_largo = (
        lado_alto
        & ((z <= z_salida_efectivo) | (z >= z_stop_efectivo) | forzado)
    ).fillna(False)

    salidas_corto = (
        lado_bajo
        & ((z >= -z_salida_efectivo) | (z <= -z_stop_efectivo) | forzado)
    ).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto