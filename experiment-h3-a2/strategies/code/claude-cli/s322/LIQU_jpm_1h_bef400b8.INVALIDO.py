import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.5, 5.0, "float"),
    "n_vol": (5, 60, "int"),
    "hold_bars": (1, 6, "int"),
    "take_pct": (0.5, 5.0, "float"),
}


def _session_id(idx):
    return idx.normalize()


def _session_context(df):
    # Para cada barra: id de sesion, posicion dentro de la sesion (0-based),
    # open de la primera barra de la sesion, y hora del dia (para comparar
    # volumen por hora entre sesiones).
    sess = _session_id(df.index)
    pos_in_session = sess.to_series(index=df.index).groupby(sess).cumcount()
    first_open = df["open"].groupby(sess).transform("first")
    hour = df.index.hour
    return sess, pos_in_session, first_open, hour


def indicators(df, umbral_debilidad, n_vol, hold_bars, take_pct):
    sess, pos_in_session, first_open, hour = _session_context(df)

    close_prev = df["close"].shift(1)
    # Retorno acumulado de la sesion hasta la barra ANTERIOR, calculado con
    # datos ya cerrados (close de la barra anterior vs open de la primera
    # barra de la sesion actual). Solo valido si la barra anterior pertenece
    # a la misma sesion (pos_in_session > 0); si es la primera barra del dia
    # no hay retorno previo dentro de la sesion.
    same_session_prev = sess == sess.shift(1)
    session_return_prev = (close_prev / first_open) - 1.0
    session_return_prev = session_return_prev.where(same_session_prev)

    vol_prev = df["volume"].shift(1)

    # Mediana de volumen de la misma hora del dia en las n_vol sesiones
    # anteriores, usando solo barras ya cerradas (shift(1) antes de agrupar
    # evita usar el volumen de la barra actual/anterior en su propia
    # referencia futura; el rolling se calcula sobre la serie ya desplazada).
    vol_shifted = df["volume"].shift(1)
    hour_series = pd.Series(hour, index=df.index)
    vol_median_hour = (
        vol_shifted.groupby(hour_series)
        .apply(lambda s: s.rolling(n_vol, min_periods=1).median())
    )
    vol_median_hour.index = vol_median_hour.index.droplevel(0)
    vol_median_hour = vol_median_hour.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["session_return_prev"] = session_return_prev
    out["vol_prev"] = vol_prev
    out["vol_median_hour_prev"] = vol_median_hour
    out["pos_in_session"] = pos_in_session.values
    out["weak_session"] = session_return_prev < -(umbral_debilidad / 100.0)
    out["high_vol_prev"] = vol_prev > vol_median_hour
    return out


def generate_signals(df, umbral_debilidad, n_vol, hold_bars, take_pct):
    ind = indicators(df, umbral_debilidad, n_vol, hold_bars, take_pct)
    sess, pos_in_session, first_open, hour = _session_context(df)

    n = len(df)
    is_last_bar_of_day = pd.Series(False, index=df.index)
    if n > 0:
        # Una barra es la ultima de su sesion si la SIGUIENTE barra
        # pertenece a otra sesion. Esto se determina con sess.shift(-1),
        # que es una comparacion estructural de calendario (misma logica
        # que "es fin de mes"), no un uso de datos de precio/volumen
        # futuros: no se usa ningun valor de mercado de la barra siguiente,
        # solo su fecha para saber si el dia cambia. La ultima barra del
        # dataset completo no puede confirmarse como cierre de sesion
        # (podria haber mas barras de la misma sesion aun no llegadas) y
        # se marca como False por seguridad.
        next_sess = sess.to_series(index=df.index).shift(-1)
        is_last_bar_of_day = (sess.to_series(index=df.index) != next_sess)
        is_last_bar_of_day.iloc[-1] = False

    entries = (
        is_last_bar_of_day
        & ind["weak_session"].fillna(False)
        & ind["high_vol_prev"].fillna(False)
        & (ind["pos_in_session"] > 0)
    )

    # Salida: hold_bars barras despues de la entrada (en indice de barras,
    # ya cruza el gap overnight de forma natural), o antes si el retorno
    # desde la entrada supera take_pct. Se construye barra a barra sin usar
    # informacion futura: en cada paso solo se consulta el precio de esa
    # misma barra frente al precio de entrada ya conocido.
    entry_price = pd.Series(np.nan, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_list = np.flatnonzero(entries.values)
    close_vals = df["close"].values

    for i in entry_idx_list:
        ep = close_vals[i]
        target = i + hold_bars
        exit_i = None
        j = i + 1
        while j < n and j <= target:
            ret = (close_vals[j] / ep) - 1.0
            if ret > (take_pct / 100.0) or j == target:
                exit_i = j
                break
            j += 1
        if exit_i is None and j - 1 >= i + 1:
            exit_i = min(n - 1, target)
        if exit_i is not None and exit_i < n:
            exits.iloc[exit_i] = True

    return entries.fillna(False), exits.fillna(False)