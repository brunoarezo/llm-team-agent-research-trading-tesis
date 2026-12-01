import pandas as pd
import numpy as np


PARAM_SPACE = {
    "umbral_caida": (0.005, 0.05, "float"),
    "hold_max": (10, 100, "int"),
    "hora_cierre": (13, 19, "int"),
    "hora_apertura": (4, 11, "int"),
}


def _construir_base(df_a, df_b, hora_cierre, hora_apertura):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    horas = pd.Series(idx.hour, index=idx)
    is_close_bar = horas == hora_cierre
    is_open_bar = horas == hora_apertura

    spread = np.log(close_a) - np.log(close_b)

    precio_cierre_sesion = close_a.where(is_close_bar).ffill()
    precio_apertura_sesion = close_a.where(is_open_bar).ffill()

    retorno_sesion_dax = (precio_cierre_sesion / precio_apertura_sesion) - 1.0

    base = pd.DataFrame(
        {
            "close_a": close_a,
            "close_b": close_b,
            "spread": spread,
            "hora": horas,
            "is_close_bar": is_close_bar.astype(int),
            "is_open_bar": is_open_bar.astype(int),
            "retorno_sesion_dax": retorno_sesion_dax,
        },
        index=idx,
    )
    return base, is_close_bar, is_open_bar


def indicators(df_a, df_b, umbral_caida, hold_max, hora_cierre, hora_apertura):
    base, _, _ = _construir_base(df_a, df_b, hora_cierre, hora_apertura)
    base["umbral_caida"] = umbral_caida
    base["filtro_no_crisis"] = (base["retorno_sesion_dax"] >= -umbral_caida).astype(int)
    return base


def generate_signals(df_a, df_b, umbral_caida, hold_max, hora_cierre, hora_apertura):
    base, is_close_bar, is_open_bar = _construir_base(df_a, df_b, hora_cierre, hora_apertura)
    idx = base.index
    n = len(idx)

    filtro_no_crisis = base["retorno_sesion_dax"] >= -umbral_caida

    cierre_arr = is_close_bar.to_numpy()
    apertura_arr = is_open_bar.to_numpy()
    filtro_arr = filtro_no_crisis.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if apertura_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cierre_arr[i] and filtro_arr[i]:
                entradas_largo_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo_arr, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(False, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(False, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto