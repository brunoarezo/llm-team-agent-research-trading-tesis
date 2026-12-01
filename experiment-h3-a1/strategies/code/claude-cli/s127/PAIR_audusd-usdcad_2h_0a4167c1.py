import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "vol_lookback": (100, 400, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Spread neutral al dólar: log(audusd) + log(usdcad) (equivalente a -log(audcad))
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    # Mediana móvil de la propia desviación (con datos ya cerrados) para filtrar
    # regímenes de volatilidad de residuo muy baja ("residuo muerto").
    vol_mediana = desviacion.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    vol_activa = desviacion > vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_activa"] = vol_activa

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_lookback, hold_max)

    z = ind["z"]
    vol_activa = ind["vol_activa"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_activa.to_numpy()

    valid = ~np.isnan(z_vals)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        vi = bool(vol_vals[i]) if not np.isnan(vol_vals[i]) else False

        if estado == 0:
            if vi and zi < -umbral_z_entrada:
                ent_l[i] = True
                estado = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_z_entrada:
                ent_c[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if zi > -umbral_z_salida or barras_en_posicion >= hold_max:
                sal_l[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if zi < umbral_z_salida or barras_en_posicion >= hold_max:
                sal_c[i] = True
                estado = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto