import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 70, "int"),          # nº de barras de sesión para media/desv del spread (centro ~40 ≈ 2 sesiones)
    "umbral_z": (0.5, 2.5, "float"),      # umbral de entrada en z-score (centro ~1.5)
    "barras_max_posicion": (6, 26, "int"),  # salida forzosa tras N barras en posición (centro ~16)
}

_SESION_INICIO = pd.Timestamp("14:30").time()
_SESION_FIN = pd.Timestamp("21:00").time()


def _info_sesion(idx):
    """Marca qué barras caen dentro de la franja de contado US y cuáles son
    la primera barra de cada sesión. Solo usa la barra actual y la anterior,
    nunca información futura."""
    times = idx.time
    en_sesion = (times >= _SESION_INICIO) & (times <= _SESION_FIN)
    fechas = idx.date

    n = len(idx)
    primera_barra = np.zeros(n, dtype=bool)
    for i in range(n):
        if not en_sesion[i]:
            continue
        if i == 0:
            primera_barra[i] = True
        elif (not en_sesion[i - 1]) or (fechas[i] != fechas[i - 1]):
            primera_barra[i] = True

    return pd.Series(en_sesion, index=idx), pd.Series(primera_barra, index=idx)


def indicators(df_a, df_b, ventana, umbral_z, barras_max_posicion):
    idx = df_a.index
    en_sesion, primera_barra = _info_sesion(idx)

    close_b = df_b["close"].reindex(idx)
    log_spread = np.log(df_a["close"]) - np.log(close_b)

    # La media y la desviación del spread se calculan encadenando SOLO las
    # barras que pertenecen a la franja horaria de contado, para que la
    # ventana de "ventana" barras equivalga a barras realmente comparables
    # (sin huecos nocturnos). Es una operación puramente causal: cada punto
    # usa únicamente barras de sesión anteriores o iguales a él.
    spread_sesion = log_spread[en_sesion]
    media_sesion = spread_sesion.rolling(window=ventana, min_periods=ventana).mean()
    desv_sesion = spread_sesion.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    media = media_sesion.reindex(idx)
    desv = desv_sesion.reindex(idx)

    z_score = (log_spread - media) / desv
    z_score = z_score.where(en_sesion)

    return pd.DataFrame(
        {
            "log_spread": log_spread,
            "media_spread": media,
            "desv_spread": desv,
            "z_score": z_score,
            "en_sesion": en_sesion,
            "primera_barra_sesion": primera_barra,
        },
        index=idx,
    )


def generate_signals(df_a, df_b, ventana, umbral_z, barras_max_posicion):
    ind = indicators(df_a, df_b, ventana, umbral_z, barras_max_posicion)
    idx = df_a.index

    z_vals = ind["z_score"].to_numpy()
    en_sesion_vals = ind["en_sesion"].to_numpy()
    primera_barra_vals = ind["primera_barra_sesion"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0
    prev_z = np.nan

    for i in range(n):
        zi = z_vals[i]
        valido = en_sesion_vals[i] and not np.isnan(zi)
        if not valido:
            continue

        es_primera = primera_barra_vals[i]
        if es_primera:
            # nueva sesión: no comparamos con el cierre de la sesión anterior
            prev_z = np.nan

        exit_happened = False

        if posicion != 0:
            barras_en_posicion += 1
            cruce_cero = False
            if not np.isnan(prev_z):
                if posicion == 1 and prev_z < 0.0 and zi >= 0.0:
                    cruce_cero = True
                elif posicion == -1 and prev_z > 0.0 and zi <= 0.0:
                    cruce_cero = True
            forzado = barras_en_posicion >= barras_max_posicion

            if cruce_cero or forzado:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0
                exit_happened = True

        if posicion == 0 and not exit_happened and not es_primera:
            if zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        prev_z = zi

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )