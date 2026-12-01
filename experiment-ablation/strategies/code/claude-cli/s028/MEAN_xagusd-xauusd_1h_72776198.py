import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_stats": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, ventana_stats, umbral_entrada, umbral_salida, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a).diff()
    log_ret_b = np.log(close_b).diff()

    r_a = log_ret_a.rolling(ventana).sum()
    r_b = log_ret_b.rolling(ventana).sum()

    spread = r_a - r_b

    media = spread.rolling(ventana_stats).mean()
    desv = spread.rolling(ventana_stats).std()

    z = (spread - media) / desv

    min_a = close_a.rolling(ventana_stats).min()
    max_a = close_a.rolling(ventana_stats).max()
    nuevo_minimo_a = close_a <= min_a
    nuevo_maximo_a = close_a >= max_a

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["nuevo_minimo_a"] = nuevo_minimo_a
    out["nuevo_maximo_a"] = nuevo_maximo_a
    return out


def generate_signals(df_a, df_b, ventana, ventana_stats, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, ventana_stats, umbral_entrada, umbral_salida, max_barras)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    cond_largo_bruta = (z < -umbral_entrada) & (~ind["nuevo_minimo_a"]) & z_valid
    cond_corto_bruta = (z > umbral_entrada) & (~ind["nuevo_maximo_a"]) & z_valid
    cond_salida_reversion = (z.abs() < umbral_salida) & z_valid

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_largo_vals = cond_largo_bruta.values
    cond_corto_vals = cond_corto_bruta.values
    cond_salida_vals = cond_salida_reversion.values
    valid_vals = z_valid.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        quiere_largo = cond_largo_vals[i]
        quiere_corto = cond_corto_vals[i]
        quiere_salir_reversion = cond_salida_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            # El giro directo a corto exige salir primero en esta misma barra,
            # para que nunca coincidan salida y entrada contraria sin cerrar antes.
            salir_por_tiempo = barras_en_pos >= max_barras
            salir_por_giro = quiere_corto
            if quiere_salir_reversion or salir_por_tiempo or salir_por_giro:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                if salir_por_giro:
                    entradas_corto_arr[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= max_barras
            salir_por_giro = quiere_largo
            if quiere_salir_reversion or salir_por_tiempo or salir_por_giro:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                if salir_por_giro:
                    entradas_largo_arr[i] = True
                    posicion = 1
                    barras_en_pos = 0
        else:
            if quiere_largo and not quiere_corto:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif quiere_corto and not quiere_largo:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo[:] = entradas_largo_arr
    salidas_largo[:] = salidas_largo_arr
    entradas_corto[:] = entradas_corto_arr
    salidas_corto[:] = salidas_corto_arr

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto