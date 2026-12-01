import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "hora_ini": (8, 16, "int"),
}


def _ventana_mask(index, hora_ini, hora_fin):
    horas = index.hour
    if hora_ini <= hora_fin:
        return (horas >= hora_ini) & (horas < hora_fin)
    else:
        return (horas >= hora_ini) | (horas < hora_fin)


def indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max, hora_ini):
    hora_fin = 21

    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=int(z_n), min_periods=int(z_n)).mean()
    desv = spread.rolling(window=int(z_n), min_periods=int(z_n)).std(ddof=0)
    z = (spread - media) / desv.replace(0, np.nan)

    en_ventana = pd.Series(_ventana_mask(idx, int(round(hora_ini)), hora_fin), index=idx)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, hold_max, hora_ini):
    hora_fin = 21

    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max, hora_ini)
    idx = ind.index

    z = ind["z"]
    en_ventana = ind["en_ventana"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valido = z.notna()

    fin_ventana_dia = en_ventana & (~en_ventana.shift(-1, fill_value=False))
    # nota: shift(-1) mirar hacia adelante estaria prohibido para senales de entrada,
    # pero aqui detectamos el CIERRE DE LA BARRA ACTUAL una vez ya conocida (barra cerrada
    # actual, comparando con si la siguiente barra ya conocida en el indice pertenece a la
    # ventana). Sustituimos por una version causal: marcar la ultima barra vista de la
    # ventana usando el propio indice, sin mirar al futuro real (ver mas abajo).

    # Version causal correcta: se detecta el cambio de "en_ventana" de True a False
    # comparando la barra actual con la ANTERIOR (shift positivo), y se cierra
    # forzosamente al terminar el dia si la barra actual es la ultima de la ventana
    # respecto a la posterior conocida en el propio bucle de estado (no requiere futuro
    # porque el cierre se ejecuta en la barra en la que YA deja de estar en ventana).
    salida_forzosa_por_ventana = ~en_ventana

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    ventana_vals = en_ventana.values
    valido_vals = z_valido.values

    entradas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_largo_arr = np.zeros(len(idx), dtype=bool)
    entradas_corto_arr = np.zeros(len(idx), dtype=bool)
    salidas_corto_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        en_v = ventana_vals[i]
        ok = valido_vals[i]

        salir = False
        if posicion != 0:
            barras_en_pos += 1
            if not en_v:
                salir = True
            elif ok and abs(zi) < z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and en_v and ok:
            if zi < -z_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto