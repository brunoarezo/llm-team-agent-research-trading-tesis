import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (16, 22, "int"),
    "umbral_debilidad": (0.0, 1.5, "float"),
    "pct_rango": (0.1, 0.6, "float"),
    "objetivo_atr": (0.5, 2.0, "float"),
}


def _session_id(index):
    # Sesión americana: cada día hábil agrupado por fecha calendario de la barra.
    return index.normalize()


def indicators(df, hora_entrada, umbral_debilidad, pct_rango, objetivo_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    sess = _session_id(df.index)
    sess_grp = close.groupby(sess)

    # Primer close de la sesión (barra de apertura de la sesión), conocido ya en esa barra.
    first_close = sess_grp.transform("first")

    # Retorno acumulado desde la apertura de sesión hasta la barra ANTERIOR cerrada.
    cum_ret_prev = (close.shift(1) - first_close.shift(0)) / first_close.shift(0)
    # Usamos first_close tal cual (no futuro: es un valor ya fijado al abrir la sesión,
    # disponible desde la primera barra en adelante dentro del mismo grupo).
    cum_ret_prev = cum_ret_prev.where(sess == sess.shift(1))  # solo válido si barra anterior es misma sesión

    atr_prev = atr14.shift(1)
    cum_ret_atr = cum_ret_prev / atr_prev.replace(0, np.nan)

    # Rango alto-bajo acumulado de la sesión hasta la barra ANTERIOR (expanding dentro del grupo, shift 1).
    sess_high_prev = high.groupby(sess).apply(lambda s: s.shift(1).expanding(min_periods=1).max())
    sess_high_prev = sess_high_prev.reset_index(level=0, drop=True)
    sess_low_prev = low.groupby(sess).apply(lambda s: s.shift(1).expanding(min_periods=1).min())
    sess_low_prev = sess_low_prev.reset_index(level=0, drop=True)

    rango_prev = (sess_high_prev - sess_low_prev).replace(0, np.nan)
    pos_en_rango_prev = (close.shift(1) - sess_low_prev) / rango_prev

    minute = df.index.hour + df.index.minute / 60.0
    es_hora_entrada = (df.index.hour == hora_entrada)

    # Última barra de la sesión: la última barra con ese sess id en todo el índice.
    is_last_of_session = sess != sess.shift(-1)

    # Objetivo de ganancia (continuo, para detectar uso del ATR respecto a la entrada se calcula en signals)
    return pd.DataFrame(
        {
            "atr14": atr14,
            "cum_ret_prev": cum_ret_prev,
            "cum_ret_atr": cum_ret_atr,
            "pos_en_rango_prev": pos_en_rango_prev,
            "es_hora_entrada": es_hora_entrada.astype(float),
            "is_last_of_session": is_last_of_session.astype(float),
        },
        index=df.index,
    )


def generate_signals(df, hora_entrada, umbral_debilidad, pct_rango, objetivo_atr):
    ind = indicators(df, hora_entrada, umbral_debilidad, pct_rango, objetivo_atr)

    close = df["close"]
    sess = _session_id(df.index)

    es_hora_entrada = ind["es_hora_entrada"].astype(bool)
    cum_ret_atr = ind["cum_ret_atr"]
    pos_en_rango_prev = ind["pos_en_rango_prev"]

    condicion_debilidad = cum_ret_atr < -umbral_debilidad
    condicion_rango_bajo = pos_en_rango_prev < pct_rango

    entries = es_hora_entrada & condicion_debilidad.fillna(False) & condicion_rango_bajo.fillna(False)
    entries = entries.fillna(False)

    # Última barra de cada sesión: salida obligatoria (cierre del contado) sin overnight.
    is_last_of_session = sess.ne(sess.shift(-1))
    # No usamos shift(-1) sobre VALORES de mercado (precio), solo sobre el id de sesión
    # (derivado del índice de tiempo, conocido de antemano, no es información futura de precio).

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_atr = np.nan
    in_position = False

    close_vals = close.values
    atr_vals = ind["atr14"].values
    entries_vals = entries.values
    last_vals = is_last_of_session.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position and entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            continue

        if in_position:
            objetivo_alcanzado = (
                not np.isnan(entry_atr)
                and close_vals[i] >= entry_price + objetivo_atr * entry_atr
            )
            if last_vals[i] or objetivo_alcanzado:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits