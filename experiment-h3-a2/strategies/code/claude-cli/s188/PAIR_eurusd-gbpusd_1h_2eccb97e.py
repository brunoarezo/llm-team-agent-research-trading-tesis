import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
    "perc_std_min": (5, 40, "int"),
}

_PERC_WINDOW = 500  # ventana fija para el percentil de la desviación tipica


def indicators(df_a, df_b, ventana, umbral_z, hold_max, perc_std_min):
    log_ratio = np.log(df_a["close"] / df_b["close"])

    # Media y desviacion calculadas SOLO con barras ya cerradas: se excluye
    # la barra actual (shift(1)) para que el propio punto evaluado no
    # contamine su referencia de media/desviacion.
    media = log_ratio.rolling(ventana).mean().shift(1)
    desv = log_ratio.rolling(ventana).std().shift(1)

    zscore = (log_ratio - media) / desv

    # Percentil de la desviacion tipica dentro de su propia ventana historica
    # reciente (_PERC_WINDOW barras), usando solo datos pasados/presentes.
    min_periodos = min(_PERC_WINDOW, max(ventana, 20))
    std_percentil = desv.rolling(_PERC_WINDOW, min_periods=min_periodos).apply(
        lambda a: 100.0 * (a[-1] >= a).mean(), raw=True
    )

    df = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "std_percentil": std_percentil,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, perc_std_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, perc_std_min)
    z = ind["zscore"]
    filtro_ok = ind["std_percentil"] > perc_std_min

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    filtro_vals = filtro_ok.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if math.isnan(zi) or not isinstance(fi, (bool, np.bool_)):
            if posicion == 0:
                continue

        if posicion == 0:
            if not math.isnan(zi) and bool(fi):
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if (not math.isnan(zi) and zi >= 0) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (not math.isnan(zi) and zi <= 0) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto