import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 18, "int"),
    "hora_salida": (19, 22, "int"),
    "umbral_ret": (-0.02, 0.01, "float"),
    "max_bars": (3, 10, "int"),
}


def indicators(df, hora_entrada, hora_salida, umbral_ret, max_bars):
    open_ = df["open"]
    close = df["close"]

    dia = df.index.normalize()
    dia_series = pd.Series(dia, index=df.index)
    fecha_cambia = dia_series.ne(dia_series.shift(1))

    apertura_dia = open_.where(fecha_cambia).ffill()

    ret_acumulado_dia = close / apertura_dia - 1.0

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["apertura_dia"] = apertura_dia
    out["ret_acumulado_dia"] = ret_acumulado_dia
    out["hora"] = hora
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, max_bars):
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret, max_bars)
    hora = ind["hora"]
    ret_acumulado_dia = ind["ret_acumulado_dia"]

    es_barra_entrada = hora == hora_entrada
    es_barra_salida = hora == hora_salida

    condicion_fade = ret_acumulado_dia < umbral_ret

    entradas = es_barra_entrada & condicion_fade

    n = len(df)
    entradas_arr = entradas.to_numpy()
    salida_hora_arr = es_barra_salida.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_desde_entrada = 0

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            forzar_salida = barras_desde_entrada >= max_bars
            if salida_hora_arr[i] or forzar_salida:
                salidas_arr[i] = True
                en_posicion = False
                barras_desde_entrada = 0

        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            barras_desde_entrada = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas