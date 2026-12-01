import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (3, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvio
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desvio, z, common_index


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    spread, media, desvio, z, common_index = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=common_index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desvio_spread"] = desvio
    out["zscore"] = z

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    spread, media, desvio, z, common_index = _spread_zscore(df_a, df_b, ventana)
    n = len(common_index)

    entradas_largo = pd.Series(False, index=common_index)
    salidas_largo = pd.Series(False, index=common_index)
    entradas_corto = pd.Series(False, index=common_index)
    salidas_corto = pd.Series(False, index=common_index)

    if n == 0:
        return entradas_largo, salidas_largo, entradas_corto, salidas_corto

    # Detectar primera barra de cada sesion (por cambio de fecha calendario)
    dias = pd.Series(common_index.date, index=common_index)
    primera_barra_sesion = dias.ne(dias.shift(1))
    primera_barra_sesion.iloc[0] = True

    z_vals = z.values
    primera_vals = primera_barra_sesion.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        es_valido = not np.isnan(zi)
        es_primera = primera_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            salir = False
            if es_valido and zi >= -exit_z:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if salir:
                sal_l[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if es_valido and zi <= exit_z:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if salir:
                sal_c[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0 and es_valido and not es_primera:
            if zi < -entry_z:
                ent_l[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > entry_z:
                ent_c[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_l, index=common_index)
    salidas_largo = pd.Series(sal_l, index=common_index)
    entradas_corto = pd.Series(ent_c, index=common_index)
    salidas_corto = pd.Series(sal_c, index=common_index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto