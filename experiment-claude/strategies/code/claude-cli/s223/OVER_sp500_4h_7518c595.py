import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_max": (-0.02, 0.02, "float"),   # umbral de retorno de sesion (0 = cierre plano/negativo, admite algo de margen positivo)
    "hold_bars": (1, 3, "int"),          # barras 4h que se mantiene la posicion tras el cierre debil
    "stop_pct": (0.01, 0.10, "float"),   # stop de perdida maxima admitida mientras se mantiene la posicion
}


def _core(df, ret_max, hold_bars, stop_pct):
    """Calculos causales compartidos por indicators() y generate_signals().

    Se asume que la sesion diaria coincide con el dia calendario del
    indice y que cada dia repite el mismo patron horario de barras 4h
    (propiedad estructural fija del calendario de mercado, no un dato de
    precio). Con eso, la hora minima observada en todo el indice es la
    hora de apertura de sesion y la hora maxima es la hora de cierre de
    sesion: son constantes de calendario conocidas de antemano, no
    informacion de precio futura.
    """
    idx = df.index
    session_date = np.array(idx.date)
    hours = idx.hour

    open_hour = int(hours.min())
    close_hour = int(hours.max())

    is_first_bar_session = pd.Series(hours == open_hour, index=idx)
    is_last_bar_session = pd.Series(hours == close_hour, index=idx)

    # Apertura de la sesion en curso: el open de la primera barra del dia.
    # Dentro del propio dia esto ya es informacion pasada (la primera
    # barra ya se formo), nunca se usa el open de una sesion futura.
    session_open = df.groupby(session_date)["open"].transform("first")

    # Retorno acumulado de la sesion en curso hasta el cierre de la barra actual.
    session_ret_running = df["close"] / session_open - 1.0

    # Entrada: en la ultima barra 4h de la sesion ya materializada, si el
    # retorno de esa sesion hasta su cierre es negativo o queda por
    # debajo de ret_max (cierre debil).
    raw_entry = is_last_bar_session & (session_ret_running < ret_max)

    # Contador de barras transcurridas desde la ultima entrada (0 en la
    # propia barra de entrada, 1, 2, ... despues). Solo usa el pasado.
    entry_id = raw_entry.cumsum()
    has_open_trade = entry_id > 0
    bars_since_entry = raw_entry.groupby(entry_id).cumcount()

    # Precio de entrada propagado desde la ultima barra de entrada (ffill
    # solo repite hacia adelante un valor ya conocido, no anticipa nada).
    entry_price = df["close"].where(raw_entry).ffill()
    ret_since_entry = (df["close"] / entry_price - 1.0).where(has_open_trade)

    in_hold_window = has_open_trade & (bars_since_entry >= 1) & (bars_since_entry <= hold_bars)
    stop_hit = in_hold_window & (ret_since_entry < -stop_pct)
    time_exit = has_open_trade & (bars_since_entry == hold_bars)

    raw_exit = stop_hit | time_exit

    return {
        "session_ret_running": session_ret_running,
        "is_first_bar_session": is_first_bar_session,
        "is_last_bar_session": is_last_bar_session,
        "ret_since_entry": ret_since_entry,
        "bars_since_entry": bars_since_entry,
        "raw_entry": raw_entry,
        "raw_exit": raw_exit,
    }


def indicators(df, ret_max, hold_bars, stop_pct):
    c = _core(df, ret_max, hold_bars, stop_pct)
    out = pd.DataFrame(index=df.index)
    out["session_ret_running"] = c["session_ret_running"]
    out["is_first_bar_session"] = c["is_first_bar_session"].astype(float)
    out["is_last_bar_session"] = c["is_last_bar_session"].astype(float)
    out["ret_since_entry"] = c["ret_since_entry"]
    out["bars_since_entry"] = c["bars_since_entry"].astype(float)
    return out


def generate_signals(df, ret_max, hold_bars, stop_pct):
    c = _core(df, ret_max, hold_bars, stop_pct)
    entries = c["raw_entry"].fillna(False).astype(bool)
    exits = c["raw_exit"].fillna(False).astype(bool)
    return entries, exits