import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 60, "int"),        # nº de sesiones (cierres) usadas para la media/desv. de referencia
    "umbral_ret": (0.5, 3.0, "float"), # umbral en desviaciones estándar sobre el retorno de sesión
    "close_hour": (0, 23, "int"),      # hora del día (según el índice) que marca el cierre de la sesión japonesa
    "hold_max": (2, 30, "int"),        # nº máximo de barras que se mantiene la posición
}


def indicators(df_a, df_b, ventana, umbral_ret, close_hour, hold_max):
    """
    Construye, de forma estrictamente causal, el spread log(ni225)-log(sp500),
    el retorno acumulado de la sesión japonesa en curso y su z-score frente a
    las 'ventana' sesiones cerradas anteriores.

    Notas de causalidad:
    - 'is_session_close' se define con la hora del propio timestamp de la barra
      (close_hour es un parámetro fijo, no se deriva de otras filas): es segura
      bajo truncado, cada fila decide su valor sin mirar ninguna otra.
    - 'is_new_session' compara la fecha de la barra actual con la de la barra
      inmediatamente anterior (shift(1), hacia atrás): segura.
    - 'session_open' usa transform('first') por sesión: el primer valor de un
      grupo es, por construcción, cronológicamente anterior o igual a
      cualquier otra fila del mismo grupo, así que nunca usa información del
      futuro (a diferencia de 'last'/'max').
    - La media y la desviación de referencia se calculan sobre la serie ya
      reducida a solo los cierres de sesión conocidos, con un rolling hacia
      atrás y un shift(1) adicional para excluir la sesión actual de su propia
      referencia.
    """
    idx = df_a.index
    close_hour_i = int(round(close_hour))
    ventana_i = int(ventana)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(idx)

    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    is_new_session = date.ne(date.shift(1))
    if len(is_new_session) > 0:
        is_new_session.iloc[0] = False
    session_id = is_new_session.cumsum()

    is_session_close = (hour == close_hour_i)

    session_open = spread.groupby(session_id).transform("first")
    session_cum_ret = spread - session_open

    session_ret_at_close = session_cum_ret.where(is_session_close)

    close_vals = session_ret_at_close.dropna()
    roll_mean_close = close_vals.rolling(window=ventana_i, min_periods=ventana_i).mean().shift(1)
    roll_std_close = close_vals.rolling(window=ventana_i, min_periods=ventana_i).std().shift(1)

    roll_mean = roll_mean_close.reindex(idx)
    roll_std = roll_std_close.reindex(idx)

    z_session = (session_ret_at_close - roll_mean) / roll_std
    z_session = z_session.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["session_id"] = session_id
    out["is_new_session"] = is_new_session
    out["is_session_close"] = is_session_close
    out["session_cum_ret"] = session_cum_ret
    out["session_ret_at_close"] = session_ret_at_close
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["z_session"] = z_session
    return out


def generate_signals(df_a, df_b, ventana, umbral_ret, close_hour, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_ret, close_hour, hold_max)
    idx = df_a.index
    n = len(idx)

    is_close = ind["is_session_close"].to_numpy()
    is_reopen = ind["is_new_session"].to_numpy()
    z = ind["z_session"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    umbral = float(umbral_ret)
    hold_max_i = int(hold_max)

    position = 0  # 0 = plano, 1 = largo spread (compra ni225/vende sp500), -1 = corto spread
    entry_i = -1

    for i in range(n):
        # 1) gestionar salida de una posición abierta con información conocida hasta la barra i
        if position != 0:
            bars_held = i - entry_i
            if is_reopen[i] or bars_held >= hold_max_i:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                entry_i = -1
                continue  # no se abre una nueva posición en la misma barra del cierre

        # 2) evaluar entrada solo si estamos planos y la sesión japonesa acaba de cerrar
        if position == 0 and is_close[i] and not np.isnan(z[i]):
            if z[i] < -umbral:
                entradas_largo[i] = True
                position = 1
                entry_i = i
            elif z[i] > umbral:
                entradas_corto[i] = True
                position = -1
                entry_i = i

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto