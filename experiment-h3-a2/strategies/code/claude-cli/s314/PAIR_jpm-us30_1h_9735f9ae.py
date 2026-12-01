import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _session_position(index):
    dias = pd.Series(index.date, index=index)
    cambio_dia = dias != dias.shift(1)
    cambio_dia.iloc[0] = True
    return cambio_dia


def _es_viernes_ultima_barra(index):
    dias = pd.Series(index.date, index=index)
    es_viernes = index.weekday == 4
    cambia_luego = dias != dias.shift(-1)
    cambia_luego.iloc[-1] = True
    return pd.Series(es_viernes & cambia_luego.values, index=index)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv.replace(0, np.nan)

    primera_barra_sesion = _session_position(idx)

    out = pd.DataFrame(index=idx)
    out["spread"] = r
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = z
    out["primera_barra_sesion"] = primera_barra_sesion
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, z_stop, hold_max)
    idx = ind.index
    z = ind["zscore"]
    primera_barra = ind["primera_barra_sesion"]
    ultima_barra_viernes = _es_viernes_ultima_barra(idx)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    primera_vals = primera_barra.values
    viernes_vals = ultima_barra_viernes.values

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if estado == 0:
            barras_en_pos = 0
            if valido and not primera_vals[i]:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barras_en_pos = 1
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barras_en_pos = 1
        else:
            barras_en_pos += 1
            salir = False

            if valido:
                if abs(zi) < umbral_salida:
                    salir = True
                elif abs(zi) >= z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if viernes_vals[i]:
                salir = True

            if salir:
                if estado == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto