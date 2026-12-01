import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Reversión del spread ndx / sp500 en ventana nocturna (fuera de contado NY),
# anclado a una media de largo plazo del ratio log(ndx) - log(sp500).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (100, 500, "int"),          # ventana del ancla de largo plazo y de su desv. est.
    "g": (0.8, 2.8, "float"),              # multiplicador de desviaciones para el umbral de entrada
    "hora_inicio_ny": (11, 17, "int"),     # hora (en la tz del índice) de apertura del contado NY
    "hora_fin_ny": (18, 23, "int"),        # hora (en la tz del índice) de cierre del contado NY
    "h": (4, 24, "int"),                   # stop por tiempo, en barras, dentro de una posición abierta
}


def indicators(df_a, df_b, ventana, g, hora_inicio_ny, hora_fin_ny, h):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    # Ratio log del par (ndx = A, sp500 = B)
    L = np.log(close_a) - np.log(close_b)

    # Ancla de largo plazo: media de las `ventana` barras previas, desplazada
    # una barra para que A(t) nunca incluya L(t).
    A = L.rolling(ventana, min_periods=ventana).mean().shift(1)

    # Desviación del ratio respecto al ancla y su volatilidad reciente.
    D = L - A
    desv_est = D.rolling(ventana, min_periods=ventana).std()
    zscore = D / desv_est

    hour = idx.hour
    session_ny = pd.Series((hour >= hora_inicio_ny) & (hour < hora_fin_ny), index=idx)
    night = ~session_ny

    out = pd.DataFrame(
        {
            "L": L,
            "A": A,
            "D": D,
            "desv_est": desv_est,
            "zscore": zscore,
            "session_ny": session_ny,
            "night": night,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, g, hora_inicio_ny, hora_fin_ny, h):
    ind = indicators(df_a, df_b, ventana, g, hora_inicio_ny, hora_fin_ny, h)
    idx = ind.index
    n = len(idx)

    D = ind["D"].values
    desv_est = ind["desv_est"].values
    session_ny = ind["session_ny"].values
    night = ind["night"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0            # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0
    prev_session = False    # estado de sesión NY en la barra anterior

    for i in range(n):
        d = D[i]
        s = desv_est[i]
        is_session = bool(session_ny[i])
        is_night = bool(night[i])
        valid = not (np.isnan(d) or np.isnan(s) or s == 0.0)

        # Primera barra de contado NY tras una racha fuera de sesión.
        first_session_bar = is_session and not prev_session

        exited_this_bar = False
        if position != 0:
            bars_in_position += 1
            exit_now = False
            if first_session_bar:
                exit_now = True
            elif valid and position == 1 and d >= 0.0:
                exit_now = True
            elif valid and position == -1 and d <= 0.0:
                exit_now = True
            elif bars_in_position >= h:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_position = 0
                exited_this_bar = True

        # Solo se buscan entradas nuevas si estamos planos, no acabamos de
        # salir en esta misma barra, y la barra cerrada cae fuera del
        # contado de Nueva York.
        if position == 0 and not exited_this_bar and valid and is_night:
            umbral = g * s
            if d < -umbral:
                entradas_largo[i] = True
                position = 1
                bars_in_position = 0
            elif d > umbral:
                entradas_corto[i] = True
                position = -1
                bars_in_position = 0

        prev_session = is_session

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto