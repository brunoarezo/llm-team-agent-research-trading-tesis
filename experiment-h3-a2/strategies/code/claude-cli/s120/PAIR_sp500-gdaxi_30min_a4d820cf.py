import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "z_n": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "hora_ini": (12, 15, "int"),
    "hora_fin": (15, 18, "int"),
}


def _en_ventana(index, hora_ini, hora_fin):
    horas = index.hour + index.minute / 60.0
    return (horas >= hora_ini) & (horas < hora_fin)


def indicators(df_a, df_b, lookback, z_n, z_entrada, hora_ini, hora_fin):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = close_a / close_a.shift(lookback) - 1.0
    r_b = close_b / close_b.shift(lookback) - 1.0

    spread = r_a - r_b
    media = spread.rolling(z_n).mean()
    desv = spread.rolling(z_n).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    en_ventana = pd.Series(_en_ventana(spread.index, hora_ini, hora_fin), index=spread.index)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "en_ventana": en_ventana,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entrada, hora_ini, hora_fin):
    ind = indicators(df_a, df_b, lookback, z_n, z_entrada, hora_ini, hora_fin)
    z = ind["z"]
    en_ventana = ind["en_ventana"].fillna(False)

    idx = z.index
    horas = idx.hour + idx.minute / 60.0
    # última barra de la ventana del día (fin de ventana): hora >= hora_fin - eps pero ya no pertenece a en_ventana
    # se detecta comparando con la siguiente barra: si esta barra está en ventana y la próxima no (o cambia de día)
    fin_ventana = pd.Series(False, index=idx)
    if len(idx) > 1:
        en_vent_vals = en_ventana.values
        dias = idx.normalize()
        cambia_dia = np.zeros(len(idx), dtype=bool)
        cambia_dia[:-1] = dias.values[1:] != dias.values[:-1]
        cambia_dia[-1] = True
        sale_ventana = np.zeros(len(idx), dtype=bool)
        sale_ventana[:-1] = en_vent_vals[:-1] & (~en_vent_vals[1:])
        sale_ventana[-1] = en_vent_vals[-1]
        fin_ventana = pd.Series(en_vent_vals & (sale_ventana | cambia_dia), index=idx)

    z_valido = z.notna()

    barato = (z < -z_entrada) & en_ventana & z_valido
    caro = (z > z_entrada) & en_ventana & z_valido

    entradas_largo = barato & (~caro)
    entradas_corto = caro & (~barato)

    condicion_cierre_z = z.abs() < 0.3
    salida_generica = (condicion_cierre_z.fillna(False) | fin_ventana | (~en_ventana))

    salidas_largo = salida_generica.copy()
    salidas_corto = salida_generica.copy()

    # Evitar que una barra de entrada sea simultáneamente de salida por la propia condición
    salidas_largo = salidas_largo & (~entradas_largo)
    salidas_corto = salidas_corto & (~entradas_corto)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto