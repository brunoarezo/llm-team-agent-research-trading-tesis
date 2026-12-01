import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_vol": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (24, 336, "int"),
}


def indicators(df_a, df_b, ventana, ventana_vol, umbral_z, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    # Volatilidad realizada del residuo: desviación de las diferencias de r
    dr = r.diff()
    vol_real = dr.rolling(window=ventana_vol, min_periods=ventana_vol).std()
    vol_mediana = vol_real.rolling(window=ventana, min_periods=ventana).median()
    filtro_vol_ok = vol_real < vol_mediana

    z_stop = umbral_z + (umbral_z - z_salida)

    df = pd.DataFrame(index=df_a.index)
    df["r"] = r
    df["media_r"] = media
    df["desv_r"] = desv
    df["z"] = z
    df["vol_realizada"] = vol_real
    df["vol_mediana"] = vol_mediana
    df["filtro_vol_ok"] = filtro_vol_ok
    df["z_stop"] = z_stop

    return df


def generate_signals(df_a, df_b, ventana, ventana_vol, umbral_z, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_vol, umbral_z, z_salida, hold_max)

    z = ind["z"]
    filtro_vol_ok = ind["filtro_vol_ok"].fillna(False)
    z_stop = ind["z_stop"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & filtro_vol_ok

    # Condiciones base de entrada (spread barato -> largo; spread caro -> corto)
    cond_entrada_largo = valid & (z < -umbral_z)
    cond_entrada_corto = valid & (z > umbral_z)

    # Simulación secuencial de estado para gestionar hold_max y exclusividad
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_largo_vals = cond_entrada_largo.values
    cond_corto_vals = cond_entrada_corto.values
    z_stop_vals = z_stop.values

    sal_largo_vals = np.zeros(n, dtype=bool)
    sal_corto_vals = np.zeros(n, dtype=bool)
    ent_largo_vals = np.zeros(n, dtype=bool)
    ent_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zstopi = z_stop_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            z_valido = not np.isnan(zi)
            salir = False
            if z_valido and abs(zi) < z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif z_valido and abs(zi) > zstopi:
                salir = True
            if salir:
                sal_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            z_valido = not np.isnan(zi)
            salir = False
            if z_valido and abs(zi) < z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif z_valido and abs(zi) > zstopi:
                salir = True
            if salir:
                sal_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_largo_vals[i]:
                ent_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_vals[i]:
                ent_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo_vals, index=idx)
    salidas_largo = pd.Series(sal_largo_vals, index=idx)
    entradas_corto = pd.Series(ent_corto_vals, index=idx)
    salidas_corto = pd.Series(sal_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto