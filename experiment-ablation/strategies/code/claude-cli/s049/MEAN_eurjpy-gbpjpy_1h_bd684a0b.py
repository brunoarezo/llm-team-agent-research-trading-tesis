import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_momentum": (3, 12, "int"),
    "max_barras": (10, 80, "int"),
    "umbral_stop": (2.5, 5.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, ventana_momentum, max_barras, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / sigma

    # cuánto se movió el z-score en las últimas ventana_momentum barras
    # (usa únicamente valores pasados/actuales, no futuros)
    z_ref = z.shift(ventana_momentum)
    cambio_reciente = z - z_ref
    concentracion = cambio_reciente.abs() >= 1.0

    dist_umbral_largo = (-umbral_z) - z       # >0 cuando z ya cruzó el umbral de entrada largo
    dist_umbral_corto = z - umbral_z          # >0 cuando z ya cruzó el umbral de entrada corto
    dist_stop = umbral_stop - z.abs()         # <0 cuando el stop se ha superado

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "cambio_reciente": cambio_reciente,
            "concentracion": concentracion.astype(float),
            "dist_umbral_largo": dist_umbral_largo,
            "dist_umbral_corto": dist_umbral_corto,
            "dist_stop": dist_stop,
        },
        index=df_a.index,
    )
    # max_barras no altera ningún valor continuo (es un conteo de barras en
    # posición, que es estado de la señal, no del indicador), pero se declara
    # para mantener la firma alineada con PARAM_SPACE.
    _ = max_barras
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_momentum, max_barras, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, ventana_momentum, max_barras, umbral_stop)
    z = ind["z"]
    concentracion = ind["concentracion"].astype(bool)

    raw_long = (z < -umbral_z) & concentracion
    raw_short = (z > umbral_z) & concentracion

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pos = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    rl_vals = raw_long.to_numpy()
    rs_vals = raw_short.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        rl = bool(rl_vals[i])
        rs = bool(rs_vals[i])

        if pos == 1:
            barras_en_pos += 1
            debe_salir = (zi >= 0) or (zi <= -umbral_stop) or (barras_en_pos >= max_barras) or rs
            if debe_salir:
                salidas_largo.iat[i] = True
                pos = 0
                barras_en_pos = 0
                if rs:
                    # el giro se ejecuta en la misma barra: cierra largo y abre corto a la vez
                    entradas_corto.iat[i] = True
                    pos = -1
                    barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            debe_salir = (zi <= 0) or (zi >= umbral_stop) or (barras_en_pos >= max_barras) or rl
            if debe_salir:
                salidas_corto.iat[i] = True
                pos = 0
                barras_en_pos = 0
                if rl:
                    entradas_largo.iat[i] = True
                    pos = 1
                    barras_en_pos = 0
        else:
            if rl:
                entradas_largo.iat[i] = True
                pos = 1
                barras_en_pos = 0
            elif rs:
                entradas_corto.iat[i] = True
                pos = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto