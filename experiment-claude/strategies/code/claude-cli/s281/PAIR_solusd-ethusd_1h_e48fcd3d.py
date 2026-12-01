import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    vol_a = df_a["volume"].reindex(idx)
    vol_b = df_b["volume"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    actividad = vol_a + vol_b
    actividad_mediana = actividad.rolling(ventana, min_periods=ventana).median()
    actividad_alta = actividad > actividad_mediana

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["actividad"] = actividad
    out["actividad_mediana"] = actividad_mediana
    out["actividad_alta"] = actividad_alta
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    actividad_alta = ind["actividad_alta"]

    valid = z.notna()

    entradas_largo = (z <= -umbral_entrada) & actividad_alta & valid
    entradas_corto = (z >= umbral_entrada) & actividad_alta & valid

    salida_reversion = (z.abs() <= umbral_salida) & valid
    salida_stop = (z.abs() >= umbral_stop) & valid
    salida_generica = (salida_reversion | salida_stop).fillna(False)

    n = len(z)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_arr = salida_generica.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salida_arr[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_arr[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = entradas_largo & (~pd.Series(salidas_largo, index=z.index)) 
    entradas_corto_final = entradas_corto & (~pd.Series(salidas_corto, index=z.index))

    # Asegurar exclusividad estricta: si coinciden entrada largo y corto (no debería pasar
    # dado el signo del umbral), se descartan ambas.
    conflicto = entradas_largo_final & entradas_corto_final
    entradas_largo_final = entradas_largo_final & (~conflicto)
    entradas_corto_final = entradas_corto_final & (~conflicto)

    salidas_largo_s = pd.Series(salidas_largo, index=z.index)
    salidas_corto_s = pd.Series(salidas_corto, index=z.index)

    return (
        entradas_largo_final.fillna(False),
        salidas_largo_s.fillna(False),
        entradas_corto_final.fillna(False),
        salidas_corto_s.fillna(False),
    )