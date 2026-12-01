import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.0, 1.0, "float"),
    "umbral_z_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread(df_a, df_b):
    norm_a = df_a["close"] / df_a["close"].iloc[0]
    norm_b = df_b["close"] / df_b["close"].iloc[0]
    return np.log(norm_a) - np.log(norm_b)


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    s = _spread(df_a, df_b)

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv

    # cambio absoluto del spread barra a barra: mide si la dislocación
    # sigue ampliándose o si el impulso ya se ha agotado
    delta_s = s.diff().abs()
    # percentil alto (0.8) del cambio absoluto reciente, usando solo
    # información pasada (ventana histórica, sin la barra actual incluida
    # de forma anticipada: rolling estándar es causal)
    umbral_delta = delta_s.rolling(ventana, min_periods=ventana).quantile(0.8)
    agotado = delta_s <= umbral_delta

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["delta_s"] = delta_s
    out["umbral_delta"] = umbral_delta
    out["agotado"] = agotado
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max)
    z = ind["z"]
    agotado = ind["agotado"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    agotado_vals = agotado.to_numpy()

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ag = agotado_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            # spread barato y dislocación agotándose -> largo el spread
            if zi < -umbral_z_entrada and ag:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            # spread caro y dislocación agotándose -> corto el spread
            elif zi > umbral_z_entrada and ag:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            salir = False
            # reversión hacia/atravesando el umbral de salida (contrario a la entrada)
            if zi >= -umbral_z_salida:
                salir = True
            # stop: la dislocación se sigue ampliando en contra más allá de lo razonable
            elif zi < -umbral_z_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if zi <= umbral_z_salida:
                salir = True
            elif zi > umbral_z_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto