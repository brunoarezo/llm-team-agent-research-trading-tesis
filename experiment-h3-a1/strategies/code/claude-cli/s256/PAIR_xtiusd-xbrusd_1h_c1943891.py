import numpy as np
import pandas as pd

# --- Constantes fijas (no son parámetros libres: no alteran la naturaleza de
# la estrategia, solo acotan una duración logística realista de arbitraje) ---
HOLD_MAX_BARRAS = 96          # techo de barras en posición (~4 días de 1h): tiempo que tarda
                               # el arbitrajista físico en reponer el spread a su cauce.
Z_SALIDA_ABSORCION = 0.3      # |z| por debajo de esto = dislocación ya absorbida.
HORAS_SOLAPAMIENTO = (12, 13, 14, 15)  # ventana horaria Londres-NY en UTC, spread estrecho.

PARAM_SPACE = {
    "ma_n": (8, 60, "int"),          # ventana corta de media/desviación del spread log
    "z_entrada": (1.0, 3.0, "float"),  # umbral de z-score para abrir
    "z_stop": (3.0, 6.0, "float"),     # umbral de z-score que delata cambio estructural
    "disloc_n": (2, 14, "int"),        # ventana para medir el retorno de cada pata
    "ratio_pata": (1.2, 4.0, "float"), # cuánto debe dominar una pata sobre la otra
}


def indicators(df_a, df_b, ma_n, z_entrada, z_stop, disloc_n, ratio_pata):
    """
    df_a = xtiusd, df_b = xbrusd. Devuelve los valores continuos intermedios:
    el spread log, su media y desviación móviles, el z-score, los retornos
    acumulados de cada pata en la ventana de dislocación, el ratio de
    asimetría entre patas y el flag booleano de "una sola pata" y de sesión.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Spread físico WTI/Brent en log, anclado por arbitraje de entrega.
    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ma_n, min_periods=ma_n).mean()
    desviacion = spread.rolling(window=ma_n, min_periods=ma_n).std()
    desviacion_segura = desviacion.replace(0.0, np.nan)
    z = (spread - media) / desviacion_segura

    # Retorno log acumulado de cada pata en la ventana de dislocación (solo pasado).
    log_ret_a = np.log(close_a).diff()
    log_ret_b = np.log(close_b).diff()
    ret_a_disloc = log_ret_a.rolling(window=disloc_n, min_periods=disloc_n).sum()
    ret_b_disloc = log_ret_b.rolling(window=disloc_n, min_periods=disloc_n).sum()

    abs_a = ret_a_disloc.abs()
    abs_b = ret_b_disloc.abs()
    minimo = pd.concat([abs_a, abs_b], axis=1).min(axis=1).replace(0.0, np.nan)
    maximo = pd.concat([abs_a, abs_b], axis=1).max(axis=1)
    ratio_dislocacion = maximo / minimo  # >=1 siempre; grande = una pata domina

    una_pata = (ratio_dislocacion >= ratio_pata).fillna(False)

    hora = np.asarray(df_a.index.hour)
    sesion_valida = pd.Series(
        np.isin(hora, HORAS_SOLAPAMIENTO), index=df_a.index
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_media": media,
            "spread_desviacion": desviacion,
            "z": z,
            "ret_a_disloc": ret_a_disloc,
            "ret_b_disloc": ret_b_disloc,
            "ratio_dislocacion": ratio_dislocacion,
            "una_pata": una_pata,
            "sesion_valida": sesion_valida,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ma_n, z_entrada, z_stop, disloc_n, ratio_pata):
    """
    Largo del spread = largo xtiusd / corto xbrusd (spread barato, z muy negativo).
    Corto del spread = corto xtiusd / largo xbrusd (spread caro, z muy positivo).
    """
    ind = indicators(df_a, df_b, ma_n, z_entrada, z_stop, disloc_n, ratio_pata)

    z = ind["z"].to_numpy()
    una_pata = ind["una_pata"].to_numpy()
    sesion_valida = ind["sesion_valida"].to_numpy()

    n = len(z)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if sesion_valida[i] and una_pata[i]:
                if zi < -z_entrada:
                    entradas_largo[i] = True
                    posicion = 1
                    barra_entrada = i
                elif zi > z_entrada:
                    entradas_corto[i] = True
                    posicion = -1
                    barra_entrada = i

        elif posicion == 1:
            barras_en_posicion = i - barra_entrada
            if (
                abs(zi) < Z_SALIDA_ABSORCION
                or abs(zi) > z_stop
                or barras_en_posicion >= HOLD_MAX_BARRAS
            ):
                salidas_largo[i] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            barras_en_posicion = i - barra_entrada
            if (
                abs(zi) < Z_SALIDA_ABSORCION
                or abs(zi) > z_stop
                or barras_en_posicion >= HOLD_MAX_BARRAS
            ):
                salidas_corto[i] = True
                posicion = 0
                barra_entrada = -1

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )