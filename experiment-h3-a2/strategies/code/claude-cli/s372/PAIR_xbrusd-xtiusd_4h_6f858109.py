import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "mult_vol": (1.2, 3.0, "float"),
}


def _compute(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    d = np.log(close_a) - np.log(close_b)
    media = d.rolling(ventana, min_periods=ventana).mean()
    desv = d.rolling(ventana, min_periods=ventana).std()
    z = (d - media) / desv

    ventana_larga = ventana * 5
    desv_mediana = desv.rolling(ventana_larga, min_periods=ventana_larga).median()

    return idx, d, media, desv, z, desv_mediana


def indicators(df_a, df_b, ventana, umbral_z, z_salida, z_stop, mult_vol):
    idx, d, media, desv, z, desv_mediana = _compute(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["log_diff"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["regimen_ok"] = desv <= (mult_vol * desv_mediana)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, z_stop, mult_vol):
    idx, d, media, desv, z, desv_mediana = _compute(df_a, df_b, ventana)

    regimen_ok = desv <= (mult_vol * desv_mediana)
    valido = z.notna() & desv_mediana.notna() & regimen_ok

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    # Salida cuando vuelve a banda interior, por tiempo máximo o por stop en z.
    # Se construyen a partir del z-score; la gestión de hold_max (barras desde
    # entrada) se resuelve con un contador de barras en régimen de posición.
    salida_banda_largo = z >= -z_salida
    salida_banda_corto = z <= z_salida

    stop_largo = z <= -z_stop
    stop_corto = z >= z_stop

    salidas_largo = salida_banda_largo | stop_largo
    salidas_corto = salida_banda_corto | stop_corto

    # Asegurar exclusividad: una entrada no puede coincidir con su propia salida,
    # ni entrada largo con entrada corto en la misma barra (por construcción con
    # umbral_z > 0, z no puede ser simultáneamente < -umbral_z y > umbral_z).
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    entradas_largo = entradas_largo.reindex(df_a.index.union(df_b.index), fill_value=False).reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index.union(df_b.index), fill_value=False).reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index.union(df_b.index), fill_value=False).reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index.union(df_b.index), fill_value=False).reindex(df_a.index, fill_value=False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto