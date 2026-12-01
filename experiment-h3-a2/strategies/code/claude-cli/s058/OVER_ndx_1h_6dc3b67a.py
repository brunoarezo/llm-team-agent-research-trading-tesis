import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (-0.010, 0.005, "float"),
    "hold_bars": (4, 10, "int"),
    "hora_cierre": (16, 20, "int"),
    "hora_apertura": (9, 13, "int"),
}


def _session_masks(df, hora_apertura, hora_cierre):
    hours = df.index.hour
    if hora_apertura < hora_cierre:
        in_session = (hours >= hora_apertura) & (hours < hora_cierre)
    else:
        in_session = (hours >= hora_apertura) | (hours < hora_cierre)
    is_close_bar = hours == ((hora_cierre - 1) % 24)
    is_open_bar = hours == hora_apertura
    return in_session, is_close_bar, is_open_bar


def indicators(df, umbral_ret, hold_bars, hora_cierre, hora_apertura):
    in_session, is_close_bar, is_open_bar = _session_masks(
        df, hora_apertura, hora_cierre
    )

    dates = pd.Series(df.index.date, index=df.index)

    # Primer close de sesión de contado de cada día (usando el primer bar de
    # sesión visto hasta el momento, sin mirar al futuro).
    session_open_close = pd.Series(np.nan, index=df.index)
    session_open_close[is_open_bar] = df["close"][is_open_bar]
    # Propagar hacia adelante dentro del mismo día (ffill normal, no futuro).
    first_close_of_day = session_open_close.groupby(dates).ffill()

    # Retorno de sesión: close actual vs primer close de sesión del mismo día.
    session_ret = df["close"] / first_close_of_day - 1.0

    return pd.DataFrame(
        {
            "in_session": in_session.astype(float),
            "is_close_bar": is_close_bar.astype(float),
            "is_open_bar": is_open_bar.astype(float),
            "session_ret": session_ret,
        },
        index=df.index,
    )


def generate_signals(df, umbral_ret, hold_bars, hora_cierre, hora_apertura):
    ind = indicators(df, umbral_ret, hold_bars, hora_cierre, hora_apertura)

    is_close_bar = ind["is_close_bar"] > 0.5
    is_open_bar = ind["is_open_bar"] > 0.5
    session_ret = ind["session_ret"]

    entries = is_close_bar & session_ret.notna() & (session_ret < umbral_ret)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    open_idx = np.flatnonzero(is_open_bar.to_numpy())

    for i in entry_idx:
        # Busca el primer bar de apertura de contado tras la entrada.
        candidates = open_idx[open_idx > i]
        if len(candidates) > 0:
            target = candidates[0]
        else:
            target = n - 1
        # Tope de hold_bars para nunca cruzar dos noches.
        target = min(target, i + int(hold_bars))
        target = min(target, n - 1)
        exits.iloc[target] = True

    return entries, exits