import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (-0.010, 0.010, "float"),
    "hold_bars": (5, 16, "int"),
}


def indicators(df, umbral_ret, hold_bars):
    idx = df.index
    hour = idx.hour

    # Sesión de contado americana: apertura ~09:30 -> primera barra 1h con hour==9 (o 10 si no hay barra de media hora)
    # Cierre ~16:00 -> última barra completa de la sesión es la que cierra a las 16:00 (hour==15, cierra a las 16:00)
    session_open_hour = 9
    session_close_hour = 15  # barra 15:00-16:00 es la última barra completa de contado

    is_session_bar = (hour >= session_open_hour) & (hour <= session_close_hour)

    # Marca del día de sesión de contado (para agrupar apertura/cierre por día)
    session_date = pd.Series(idx.normalize(), index=idx)

    # Retorno de la sesión en curso hasta la barra actual: close_actual / open_de_la_primera_barra_de_sesion - 1
    open_price = df["open"]
    close_price = df["close"]

    # precio de apertura de sesión de cada día (primera barra de sesión del día)
    session_open_price = open_price.where(hour == session_open_hour)
    session_open_price = session_open_price.groupby(session_date).transform(
        lambda s: s.ffill()
    )

    session_return = close_price / session_open_price - 1.0
    session_return = session_return.where(is_session_bar)

    # Flag de última barra completa de la sesión de contado (cierre declarado)
    is_last_session_bar = (hour == session_close_hour)

    out = pd.DataFrame(index=idx)
    out["session_return"] = session_return
    out["is_last_session_bar"] = is_last_session_bar.astype(float)
    out["hour"] = hour.astype(float)
    out["umbral_ret_line"] = umbral_ret
    out["hold_bars_line"] = float(hold_bars)
    return out


def generate_signals(df, umbral_ret, hold_bars):
    ind = indicators(df, umbral_ret, hold_bars)
    hour = df.index.hour

    is_last_session_bar = ind["is_last_session_bar"] == 1.0
    session_return = ind["session_return"]

    # Entrada: en la última barra completa de contado, si el retorno de sesión (ya cerrado)
    # es no positivo o inferior al umbral de debilidad declarado.
    entries = is_last_session_bar & session_return.notna() & (session_return < umbral_ret)
    entries = entries.fillna(False)

    # Salida: hold fijo en barras desde la entrada, tope hold_bars para no cruzar dos noches.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    hold_bars_int = int(hold_bars)
    for pos in entry_positions:
        exit_pos = pos + hold_bars_int
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            # si no hay barra futura suficiente, cerrar en la última barra disponible
            exits.iloc[n - 1] = True

    return entries, exits