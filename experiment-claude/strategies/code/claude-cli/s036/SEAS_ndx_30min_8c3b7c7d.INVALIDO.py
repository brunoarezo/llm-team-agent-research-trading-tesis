import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),        # dias previos usados para la media del rango diurno
    "q": (1.0, 3.0, "float"),   # multiplo maximo del rango diurno medio permitido para entrar
}


def _session_maps(df):
    """Construye, sin usar informacion futura, las mascaras y series auxiliares
    necesarias: dia calendario, si la barra es la de cierre/apertura del
    contado NY, y el rango intradia acumulado dentro de la sesion diurna."""
    idx = df.index

    weekday = idx.dayofweek
    minute_of_day = idx.hour * 60 + idx.minute

    # Sesion diurna NY (contado): 09:30 - 16:00. En barras de 30min etiquetadas
    # por el inicio de la vela, la ultima barra de la sesion empieza a las
    # 15:30 (cierra a las 16:00) y la primera empieza a las 09:30.
    is_close_bar = pd.Series(
        (idx.hour == 15) & (idx.minute == 30) & (weekday < 5), index=idx
    )
    is_open_bar = pd.Series(
        (idx.hour == 9) & (idx.minute == 30) & (weekday < 5), index=idx
    )
    session_mask = pd.Series(
        (minute_of_day >= 570) & (minute_of_day <= 930) & (weekday < 5),
        index=idx,
    )

    day_key = pd.Series(idx.normalize(), index=idx)

    # High/low solo dentro de la sesion diurna; fuera de sesion se deja NaN
    # para que no contamine el rango diario.
    high_session = df["high"].where(session_mask)
    low_session = df["low"].where(session_mask)

    # Acumulado CAUSAL dentro de cada dia (solo usa barras ya vistas de ese
    # mismo dia, nunca barras futuras): en la barra de cierre coincide
    # exactamente con el rango diurno completo del dia, que en ese instante
    # ya es informacion pasada/presente, no futura.
    day_high_running = high_session.groupby(day_key).cummax()
    day_low_running = low_session.groupby(day_key).cummin()
    day_range_running = day_high_running - day_low_running

    return day_key, is_close_bar, is_open_bar, day_range_running


def indicators(df, n, q):
    day_key, is_close_bar, is_open_bar, day_range_running = _session_maps(df)

    # Rango diurno final de cada dia, tomado UNICAMENTE en la barra de cierre
    # (unico punto en que ese rango esta completo). El resto del dia queda NaN.
    close_range = day_range_running.where(is_close_bar)
    daily_series = close_range.dropna()
    daily_series.index = daily_series.index.normalize()
    daily_series = daily_series[~daily_series.index.duplicated(keep="last")]

    # Media de los n dias ANTERIORES (shift(1) excluye el dia actual, que aun
    # se esta formando cuando no estamos en la barra de cierre, y que aunque
    # este completo en la barra de cierre no debe entrar en su propia media
    # de referencia). Esto es 100% causal: para el dia t solo usa dias
    # t-n ... t-1, ya cerrados.
    avg_daily = daily_series.shift(1).rolling(n, min_periods=n).mean()

    # Se traslada el valor (constante durante todo el dia t, y que solo
    # depende de dias PREVIOS ya cerrados) a cada barra de ese dia. No hay
    # fuga de futuro: ninguna barra del dia t recibe informacion generada
    # dentro del propio dia t.
    avg_range_n = day_key.map(avg_daily)

    range_ratio = day_range_running / avg_range_n

    out = pd.DataFrame(index=df.index)
    out["day_range_running"] = day_range_running
    out["avg_range_n"] = avg_range_n
    out["range_ratio"] = range_ratio
    out["is_close_bar"] = is_close_bar.astype(int)
    out["is_open_bar"] = is_open_bar.astype(int)
    return out


def generate_signals(df, n, q):
    ind = indicators(df, n, q)

    is_close_bar = ind["is_close_bar"].astype(bool)
    is_open_bar = ind["is_open_bar"].astype(bool)
    day_range_running = ind["day_range_running"]
    avg_range_n = ind["avg_range_n"]

    has_history = avg_range_n.notna()
    range_ok = day_range_running <= (q * avg_range_n)

    entries = (is_close_bar & has_history & range_ok).fillna(False)
    exits = is_open_bar.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits