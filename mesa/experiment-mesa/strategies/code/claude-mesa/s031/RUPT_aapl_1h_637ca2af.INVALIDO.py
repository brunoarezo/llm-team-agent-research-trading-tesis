import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Apple 1h: ruptura del techo del rango de apertura en la tercera barra,
# con tenencia acotada a la sesion (sin pernoctar) y target de salida en bps.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "d": (4, 40, "int"),      # bps minimos de ruptura sobre el techo de las 2 primeras barras
    "h": (2, 6, "int"),       # barras de tenencia maxima dentro de la sesion
    "g": (60, 450, "int"),    # objetivo de salida anticipada, en bps sobre la entrada
}


def _session_structure(df):
    """Devuelve (session_date, bar_pos, is_last_bar_of_session), todo causal.

    session_date se deriva del propio timestamp de la barra (metadato de
    calendario ya conocido, no un precio futuro).
    bar_pos es la posicion de la barra dentro de su sesion contando SOLO
    barras ya vistas (incluida la actual): 0 = primera barra de la sesion.
    is_last_bar_of_session marca si, dentro de su propia sesion (acotada por
    fecha de calendario, no por precio), la barra es la ultima disponible;
    se usa unicamente para forzar el cierre antes de pernoctar, nunca para
    fijar el umbral de entrada ni el tamano del rango de apertura.
    """
    idx = df.index
    if hasattr(idx, "normalize"):
        session_date = pd.Series(idx.normalize(), index=idx)
    else:
        session_date = pd.Series(idx, index=idx)

    zeros = pd.Series(np.zeros(len(df)), index=df.index)
    bar_pos = zeros.groupby(session_date).cumcount()
    is_last_bar = (zeros.groupby(session_date).cumcount(ascending=False) == 0)
    return session_date, bar_pos, is_last_bar


def indicators(df, d, h, g):
    close = df["close"]
    high = df["high"]

    _, bar_pos, is_last_bar = _session_structure(df)

    # Techo del rango de apertura = maximo de las DOS barras PREVIAS a la
    # actual (barra 1 y barra 2 de la sesion), usando solo shifts hacia
    # atras. Cuando la barra actual es la tercera de la sesion (bar_pos==2),
    # shift(1)/shift(2) apuntan exactamente a las dos primeras barras de esa
    # misma sesion (no hay huecos dentro de una sesion), sin tocar ninguna
    # barra futura.
    prev1_high = high.shift(1)
    prev2_high = high.shift(2)
    open_range_high = pd.concat([prev1_high, prev2_high], axis=1).max(axis=1)

    threshold_price = open_range_high * (1.0 + d / 10000.0)
    breakout_bps = (close - open_range_high) / open_range_high * 10000.0

    # Objetivo de salida anticipada si HOY mismo se hubiese entrado al cierre
    # actual; es solo informativo/continuo, no implica conocer el futuro.
    hypothetical_target = close * (1.0 + g / 10000.0)

    out = pd.DataFrame(index=df.index)
    out["open_range_high"] = open_range_high
    out["threshold_price"] = threshold_price
    out["breakout_bps"] = breakout_bps
    out["hypothetical_target"] = hypothetical_target
    out["bar_pos"] = bar_pos.astype(float)
    out["is_last_bar_of_session"] = is_last_bar.astype(float)
    return out


def generate_signals(df, d, h, g):
    n = len(df)
    close = df["close"].values
    high = df["high"].values
    hours = np.array([getattr(ts, "hour", -1) for ts in df.index])

    ind = indicators(df, d, h, g)
    bar_pos = ind["bar_pos"].values
    threshold_price = ind["threshold_price"].values
    is_last_bar = ind["is_last_bar_of_session"].values.astype(bool)

    # Condicion de entrada: exactamente la tercera barra de la sesion
    # (bar_pos == 2, 0-indexado), con cierre por encima del techo de las dos
    # primeras barras en al menos d puntos basicos, y nunca en una barra de
    # las 00:00 (defensivo; este instrumento no las trae).
    raw_entry = (
        (bar_pos == 2)
        & (hours != 0)
        & (~np.isnan(threshold_price))
        & (close > threshold_price)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if raw_entry[i]:
            entries[i] = True
            entry_price = close[i]
            target_price = entry_price * (1.0 + g / 10000.0)

            bars_held = 0
            j = i + 1
            exited = False
            while j < n and not exited:
                bars_held += 1
                if high[j] >= target_price:
                    exits[j] = True
                    exited = True
                elif bars_held >= h:
                    exits[j] = True
                    exited = True
                elif is_last_bar[j]:
                    # Forzar cierre al final de la sesion: nunca se pernocta.
                    exits[j] = True
                    exited = True
                j += 1

            if not exited and j > i:
                # Seguridad: si se agoto el dataframe sin disparo, cerrar en
                # la ultima barra disponible usada en el barrido.
                exits[min(j - 1, n - 1)] = True

            # Sin solapamiento: la proxima entrada se evalua recien despues
            # de la barra de salida.
            i = j
        else:
            i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits