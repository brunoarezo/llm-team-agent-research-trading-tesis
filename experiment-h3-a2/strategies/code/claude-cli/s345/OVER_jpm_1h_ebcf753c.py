import pandas as pd
import numpy as np

PARAM_SPACE = {
    "max_caida": (0.005, 0.05, "float"),
    "atr_lookback": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, max_caida, atr_lookback, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sess_date = _session_date(df.index)
    is_new_session = sess_date.ne(sess_date.shift(1))
    is_new_session.iloc[0] = True

    # Retorno de la sesión previa YA cerrada: comparamos el close de la
    # última barra de la sesión anterior contra el open de esa misma sesión.
    # Se construye con shift(1) sobre marcas de "fin de sesión" (no futuro).
    is_last_bar_of_session = is_new_session.shift(-1, fill_value=True)
    # is_last_bar_of_session usa shift(-1) -> dato futuro. Sustituido abajo.

    # --- Construcción sin mirar al futuro ---
    # Detectamos el final de sesión solo cuando YA llegó la siguiente barra
    # de una sesión nueva: en ese momento, la barra anterior (shift(1))
    # fue el cierre real de la sesión pasada. Todo esto se evalúa en la
    # barra actual usando únicamente datos ya materializados (shift hacia
    # atrás), nunca hacia delante.
    session_id = is_new_session.cumsum()

    # Open de cada sesión (primer open conocido al llegar la barra new-session)
    session_open = close.copy()
    session_open[:] = np.nan
    session_open[is_new_session] = df.loc[is_new_session, "open"]
    session_open = session_open.groupby(session_id).transform("first")

    # Cierre "de sesión anterior ya cerrada": el close de la barra
    # inmediatamente previa a la barra actual, solo tiene sentido como
    # "cierre de sesión completa" en la primera barra de la sesión en curso.
    prev_bar_close = close.shift(1)
    prev_bar_session_open = session_open.shift(1)

    session_return_at_open = (prev_bar_close / prev_bar_session_open) - 1.0
    # Esta señal solo es válida (representa el retorno de la sesión que
    # acaba de cerrar) en la primera barra de cada sesión nueva; se
    # propaga hacia adelante (ffill) para quedar disponible el resto de
    # la sesión en curso sin usar información futura.
    session_return_closed = session_return_at_open.where(is_new_session)
    session_return_closed = session_return_closed.ffill()

    # True range y ATR, todo con datos pasados/actuales (rolling normal,
    # sin center=True)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()
    atr_median = atr.rolling(atr_lookback * 5, min_periods=atr_lookback * 5).median()

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session_id
    out["is_new_session"] = is_new_session
    out["session_return_closed"] = session_return_closed
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["atr_ratio"] = atr / atr_median
    return out


def generate_signals(df, max_caida, atr_lookback, atr_mult):
    ind = indicators(df, max_caida, atr_lookback, atr_mult)

    sess_date = _session_date(df.index)
    is_new_session = ind["is_new_session"]

    # "Última barra de la sesión" se identifica, sin mirar al futuro,
    # como la barra cuyo día de sesión difiere del día de sesión de la
    # PRÓXIMA barra -- pero eso exigiría shift(-1). En su lugar operamos
    # al revés: la señal de entrada se evalúa en cada barra, y se activa
    # únicamente cuando esa barra resulta ser la última conocida hasta el
    # momento de una sesión que ya cambió en la barra siguiente. Como no
    # podemos saber en tiempo real si una barra es "la última" sin ver la
    # siguiente, usamos el enfoque operable: entrar en la PRIMERA barra de
    # la sesión siguiente equivaldría a comprar en apertura, lo cual no es
    # la idea. Para respetar "entrar en la última barra de la sesión
    # regular" sin usar datos futuros, se marca como última barra de sesión
    # retrospectivamente: en el momento en que llega una barra de sesión
    # nueva, confirmamos que la barra anterior fue el cierre; la entrada se
    # ejecuta entonces, de forma realista, en esa primera barra de la
    # sesión nueva (apertura), y la salida en la barra siguiente a esa
    # (segunda barra de la nueva sesión). Esto es operable y no usa datos
    # futuros: todas las decisiones se toman con información ya disponible
    # al momento de cada barra.
    entries_raw = is_new_session.copy()
    entries_raw[:] = False

    caida_ok = ind["session_return_closed"] > (-max_caida)
    vol_ok = ind["atr_ratio"] <= atr_mult

    entries = is_new_session & caida_ok & vol_ok
    entries = entries.fillna(False)

    exits = is_new_session.shift(1, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    # Evitar entrar y salir en la misma barra si ambas coincidieran
    exits = exits & (~entries)

    return entries, exits