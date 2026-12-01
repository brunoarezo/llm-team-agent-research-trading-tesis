import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 100, "int"),
    "k_ret": (0.5, 5.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, sma_n, k_ret, hold_bars):
    """
    Valores continuos intermedios, todos calculados de forma causal
    (solo con datos de la barra actual y anteriores):

    - sma: media móvil simple de `sma_n` barras de 2h sobre el cierre.
    - new_date_flag: 1.0 en la PRIMERA barra de cada fecha del calendario
      (detectada comparando la fecha de la barra actual con la de la barra
      anterior mediante shift(1) hacia atrás; nunca se mira la fecha de una
      barra futura). Es la anécdota estructural que reemplaza cualquier hora
      de reloj: en la primera barra de una fecha nueva ya sabemos, con datos
      pasados, que la barra anterior fue la última de la fecha que terminó.
    - session_ret: retorno de la sesión que acaba de terminar, medido como
      cierre de la última barra de esa fecha sobre el cierre de la última
      barra de la fecha previa. Se construye con close.shift(1) y un
      forward-fill de los cierres de cierre-de-fecha (ffill solo propaga
      hacia adelante valores ya conocidos, nunca mira al futuro).
    - session_ret_std: desviación típica de los `sma_n` retornos de sesión
      previos (excluyendo el retorno de la sesión actual, vía shift(1) sobre
      la serie ya reducida a puntos de cambio de fecha), mantenida constante
      entre cambios de fecha mediante ffill.
    """
    close = df["close"]
    idx = df.index

    # --- detección de cambio de fecha, solo mirando hacia atrás ---
    date_s = pd.Series(idx.date, index=idx)
    prev_date_s = date_s.shift(1)
    is_new_date = date_s != prev_date_s
    if len(is_new_date) > 0:
        is_new_date.iloc[0] = False  # sin fecha previa de referencia

    # --- filtro de estado de mercado (media móvil larga) ---
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    # --- cierre de la última barra de la fecha que acaba de terminar,
    #     propagado hacia adelante solo con información pasada ---
    day_end_close = close.shift(1).where(is_new_date)
    day_end_close_ff = day_end_close.ffill()
    prev_day_end_close = day_end_close_ff.shift(1)

    # retorno de la sesión que termina vs. la sesión anterior a esa
    session_ret = close.shift(1) / prev_day_end_close - 1.0

    # --- desviación típica de los retornos de sesión, calculada solo
    #     sobre los puntos de cambio de fecha (orden cronológico
    #     preservado), excluyendo el retorno actual, y mantenida
    #     constante entre cambios de fecha ---
    sess_ret_boundary = session_ret.where(is_new_date).dropna()
    std_boundary = sess_ret_boundary.rolling(window=sma_n, min_periods=sma_n).std()
    std_boundary_lagged = std_boundary.shift(1)
    session_ret_std = std_boundary_lagged.reindex(idx).ffill()

    out = pd.DataFrame(index=idx)
    out["sma"] = sma
    out["session_ret"] = session_ret
    out["session_ret_std"] = session_ret_std
    out["new_date_flag"] = is_new_date.astype(float)
    return out


def generate_signals(df, sma_n, k_ret, hold_bars):
    ind = indicators(df, sma_n, k_ret, hold_bars)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    sma = ind["sma"].to_numpy()
    session_ret = ind["session_ret"].to_numpy()
    session_ret_std = ind["session_ret_std"].to_numpy()
    is_new_date = ind["new_date_flag"].to_numpy() > 0.5

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            # salida inmediata por shock: cierre por debajo del mínimo de
            # la barra de entrada, corregido por k_ret * desviación típica
            if close[i] < stop_level:
                exits[i] = True
                in_position = False
                continue
            # salida temporal: tras `hold_bars` barras de la fecha nueva
            if bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                continue
        else:
            # solo se evalúa entrada en la primera barra de cada fecha,
            # usando exclusivamente datos de la fecha que acaba de cerrar
            if i > 0 and is_new_date[i]:
                sma_prev = sma[i - 1]
                prev_close = close[i - 1]
                s_ret = session_ret[i]
                s_std = session_ret_std[i]
                if (
                    not np.isnan(sma_prev)
                    and not np.isnan(s_ret)
                    and not np.isnan(s_std)
                ):
                    cond_a = prev_close > sma_prev
                    cond_b = abs(s_ret) <= k_ret * s_std
                    if cond_a and cond_b:
                        entries[i] = True
                        in_position = True
                        bars_held = 0
                        stop_level = low[i] * (1.0 - k_ret * s_std)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s