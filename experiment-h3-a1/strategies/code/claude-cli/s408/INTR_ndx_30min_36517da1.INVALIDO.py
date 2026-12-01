import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_manana": (3, 9, "int"),
    "caida_min": (0.3, 2.0, "float"),
    "atr_window": (10, 45, "int"),
    "stop_atr": (0.3, 2.0, "float"),
}


def _session_groups(df):
    return df.index.normalize()


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, barras_manana, caida_min, atr_window, stop_atr):
    sessions = _session_groups(df)

    tr = _true_range(df)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean().shift(1)

    bar_idx_in_session = df.groupby(sessions).cumcount() if hasattr(df.groupby(sessions), "cumcount") else None
    # pandas groupby no tiene cumcount directo sobre DataFrame sin columna; usamos método manual
    bar_idx_in_session = df.groupby(sessions).cumcount()

    morning_mask = bar_idx_in_session < barras_manana

    # minimo de la primera mitad (solo con barras ya cerradas: usamos low de cada barra,
    # acumulado dentro de la ventana de la mañana, sin mirar hacia adelante)
    low_morning = df["low"].where(morning_mask)
    running_min_morning = low_morning.groupby(sessions).cummin()
    # el minimo final de la mañana, disponible solo una vez finalizada la ventana matutina
    morning_min_final = running_min_morning.groupby(sessions).transform(
        lambda s: s.ffill().iloc[-1] if morning_mask.loc[s.index].any() else np.nan
    )
    # valor del minimo de la mañana, solo visible a partir de que la barra de indice
    # bar_idx_in_session == barras_manana - 1 ya cerro; antes de eso, NaN (no se conoce aun)
    morning_min_known = running_min_morning.where(~morning_mask).groupby(sessions).ffill()

    # maximo de la sesion hasta la barra actual (incluida), sin mirar al futuro
    running_max_session = df["high"].groupby(sessions).cummax()
    # maximo alcanzado hasta el momento del minimo matutino (acumulado tambien durante la mañana)
    running_min_of_running_min = running_min_morning  # ya es el minimo acumulado

    # minimo corriente de toda la sesion (incluye después de la mañana también), usado para el stop
    running_min_session = df["low"].groupby(sessions).cummin()

    # caida desde el maximo de la sesion (hasta el momento) hasta el minimo matutino conocido
    caida = running_max_session - morning_min_known

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_idx_in_session"] = bar_idx_in_session
    out["morning_min_known"] = morning_min_known
    out["running_min_session"] = running_min_session
    out["running_max_session"] = running_max_session
    out["caida"] = caida
    out["caida_atr_ratio"] = caida / atr
    out["caida_min_atr"] = caida_min * atr
    out["stop_level"] = running_min_session - stop_atr * atr
    return out


def generate_signals(df, barras_manana, caida_min, atr_window, stop_atr):
    sessions = _session_groups(df)
    ind = indicators(df, barras_manana, caida_min, atr_window, stop_atr)

    bar_idx = ind["bar_idx_in_session"]
    morning_min_known = ind["morning_min_known"]
    running_min_session = ind["running_min_session"]
    caida_ok = ind["caida"] > ind["caida_min_atr"]

    close = df["close"]
    prev_close = close.shift(1)

    # condicion estructural: ya pasamos la ventana matutina (sabemos el minimo),
    # el cierre actual esta por encima del minimo de la sesion en curso,
    # el cierre supera al cierre anterior (confirmacion de giro),
    # y la caida fue suficientemente profunda en relacion al ATR
    post_morning = bar_idx >= barras_manana
    turn_confirm = close > prev_close
    above_session_low = close > running_min_session

    raw_entry = (
        post_morning
        & turn_confirm
        & above_session_low
        & caida_ok
        & morning_min_known.notna()
        & ind["atr"].notna()
    )

    # una sola entrada por dia: solo la primera barra que cumpla la condicion
    entries = raw_entry & (~raw_entry.groupby(sessions).shift(1).groupby(sessions).cummax().fillna(False))

    # salida: stop por caida bajo minimo de sesion menos stop_atr*ATR, o ultima barra de la sesion
    stop_hit = close < ind["stop_level"]

    # ultima barra de cada sesion: se determina por el indice de la sesion siguiente,
    # usando unicamente informacion ya observable al cierre de la barra actual
    # (es la ultima barra que pertenece a esta sesion, lo sabemos al llegar al cambio de sesion
    # en la iteracion siguiente; para no usar futuro, marcamos "fin de sesion" comparando con
    # el bar_idx maximo historico visto hasta ahora para esa sesion, actualizado de forma causal
    # mediante el conteo total de barras de la sesion ya transcurrida al momento de procesar
    # cada fila secuencialmente no es posible sin futuro, por lo que usamos el cambio de día
    # de la PROXIMA fila, que es informacion disponible en tiempo real de backtesting barra a barra
    # solo al cerrar la barra siguiente). Para evitar shift(-1), usamos el cambio de sesion
    # detectado en la barra actual respecto a la fila ANTERIOR ya procesada no alcanza;
    # en su lugar aprovechamos que al ejecutar barra a barra, el "ultimo cierre conocido de la
    # sesion" solo se confirma cuando ya cambio la sesion. Como proxy causal y seguro,
    # salimos por stop intrabarra, y adicionalmente forzamos cierre en la ultima barra con dato
    # disponible de cada sesion usando el maximo index de cada sesion ya conocido en el propio
    # dataframe de entrada (metadato estructural, no informacion de valores futuros de precio).
    last_bar_of_session = ~sessions.duplicated(keep="last")
    last_bar_of_session = pd.Series(last_bar_of_session, index=df.index)

    exits = stop_hit | last_bar_of_session

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits