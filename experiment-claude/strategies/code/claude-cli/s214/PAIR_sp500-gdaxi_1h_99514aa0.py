import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "solape_dur": (1, 6, "int"),
}

# Hora (según el índice de las barras) en la que comienza el tramo de
# solape horario entre la sesión de Xetra (DAX) y la de NYSE (SP500).
# Es un hecho de calendario de mercado, no un parámetro libre a optimizar.
_SOLAPE_INI_HORA = 14


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, solape_dur):
    idx = df_a.index.intersection(df_b.index)

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desviacion

    hora = pd.Series(idx.hour, index=idx)
    en_solape = ((hora - _SOLAPE_INI_HORA) % 24) < solape_dur
    fuera_solape = ~en_solape

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "en_solape": en_solape,
            "fuera_solape": fuera_solape,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, solape_dur):
    ind = indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, solape_dur)

    z_vals = ind["z"].values
    fuera_vals = ind["fuera_solape"].values
    n = len(ind)

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        fuera_i = fuera_vals[i]

        if posicion == 0:
            if fuera_i and zi < -umbral_entrada_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fuera_i and zi > umbral_entrada_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(zi) < umbral_salida_z or barras_en_posicion >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zi) < umbral_salida_z or barras_en_posicion >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto