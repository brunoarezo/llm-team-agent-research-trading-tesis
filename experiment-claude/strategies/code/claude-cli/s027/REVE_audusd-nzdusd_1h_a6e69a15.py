import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "z_entrada": (1.0, 2.5, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "max_hold": (12, 72, "int"),
}


def _spread_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_hold):
    spread, media, desv, z = _spread_z(df_a, df_b, ventana)
    hora_londres = df_a.index.hour
    ventana_asiatica = (hora_londres >= 0) & (hora_londres < 6)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["ventana_asiatica"] = ventana_asiatica
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_hold):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_hold)
    z = ind["z"]
    ventana_asiatica = ind["ventana_asiatica"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    asia_vals = ventana_asiatica.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not math.isnan(zi) if zi is not None else False
        valido = valido and not (isinstance(zi, float) and np.isnan(zi))

        if posicion == 0:
            if valido and asia_vals[i]:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False
            if valido:
                if abs(zi) < z_salida:
                    salir = True
                elif abs(zi) >= z_stop:
                    salir = True
            if barras_en_posicion >= max_hold:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto