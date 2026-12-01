import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 250, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_dislocacion": (2.5, 5.0, "float"),
    "ventana_reciente": (8, 32, "int"),
    "umbral_vol_regimen": (1.5, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_dislocacion, ventana_reciente, umbral_vol_regimen):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / std

    salto_reciente = (spread - spread.shift(ventana_reciente)).abs()
    umbral_salto = 0.6 * std
    es_reciente = salto_reciente > umbral_salto

    rango_a = (df_a["high"] - df_a["low"])
    rango_b = (df_b["high"] - df_b["low"])
    rango_medio = (rango_a + rango_b) / 2.0
    rango_prom_24 = rango_medio.rolling(24, min_periods=24).mean()
    mediana_500 = rango_medio.rolling(500, min_periods=500).median()
    regimen_normal = rango_prom_24 <= (umbral_vol_regimen * mediana_500)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["salto_reciente"] = salto_reciente
    out["umbral_salto"] = umbral_salto
    out["es_reciente"] = es_reciente
    out["rango_prom_24"] = rango_prom_24
    out["mediana_500"] = mediana_500
    out["regimen_normal"] = regimen_normal
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_dislocacion, ventana_reciente, umbral_vol_regimen):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_dislocacion, ventana_reciente, umbral_vol_regimen)
    z = ind["z"]
    es_reciente = ind["es_reciente"].fillna(False)
    regimen_normal = ind["regimen_normal"].fillna(False)

    valido = z.notna() & es_reciente & regimen_normal

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    # exclusividad por seguridad (no deberian solaparse dado el signo opuesto)
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    cruza_cero = (z >= 0) & (z.shift(1) < 0) | (z <= 0) & (z.shift(1) > 0)
    dislocacion_rota = z.abs() > umbral_dislocacion

    salidas_largo = (z.notna() & ((z >= 0) | dislocacion_rota))
    salidas_corto = (z.notna() & ((z <= 0) | dislocacion_rota))

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto