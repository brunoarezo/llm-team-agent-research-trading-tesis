import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "percentil_vol_max": (0.80, 0.98, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, percentil_vol_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    ventana_percentil = 500
    umbral_desv = desv.rolling(
        window=ventana_percentil, min_periods=ventana
    ).quantile(percentil_vol_max)

    regimen_estable = desv <= umbral_desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "umbral_desv": umbral_desv,
            "regimen_estable": regimen_estable,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, percentil_vol_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, percentil_vol_max)
    z = ind["z"]
    regimen_estable = ind["regimen_estable"]

    valido = z.notna() & regimen_estable

    cond_largo_entrada = valido & (z <= -umbral_z)
    cond_corto_entrada = valido & (z >= umbral_z)
    cond_salida_z = z.notna() & (z.abs() <= z_salida)

    n = len(z)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    cond_largo_entrada_arr = cond_largo_entrada.to_numpy()
    cond_corto_entrada_arr = cond_corto_entrada.to_numpy()
    cond_salida_z_arr = cond_salida_z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 0:
            if cond_largo_entrada_arr[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_corto_entrada_arr[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = cond_salida_z_arr[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto