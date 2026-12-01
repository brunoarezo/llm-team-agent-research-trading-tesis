import numpy as np
import pandas as pd

# La hora de cierre de sesión es un dato de calendario del mercado (Xetra
# cierra a las 17:30 CET/CEST), no una estadistica derivada de los precios:
# se fija por diseño y NO se optimiza, tal como pide la idea. Usar la propia
# hora de la marca temporal de la barra actual no es informacion futura: es
# un atributo de la barra que ya se conoce en el instante en que se cierra.
_HORA_ULTIMA_BARRA_SESION = 17

PARAM_SPACE = {
    "hold_bars": (1, 8, "int"),
    "ret_k": (-3.0, 1.0, "float"),
    "sd_stop": (1.0, 5.0, "float"),
    "vol_window": (10, 60, "int"),
}


def _compute(df, hold_bars, ret_k, sd_stop, vol_window):
    close = df["close"]
    open_ = df["open"]

    # Clave de dia (floor de la propia marca temporal de la barra: no usa
    # ninguna barra futura, es una transformacion elemento a elemento).
    day_key = pd.Series(df.index.floor("D"), index=df.index)

    # Apertura del dia: 'first' dentro de cada grupo de dia solo toma el
    # valor de la PRIMERA barra de ese dia, que es anterior o igual (nunca
    # posterior) en el tiempo a cualquier otra barra del mismo dia. Es
    # causal para todas las barras, incluida la propia primera barra.
    day_open = open_.groupby(day_key).transform("first")
    intraday_ret = close / day_open - 1.0

    # Retorno diario "cerrado" a nivel de dia (una fila por dia), usado
    # solo para medir volatilidad de dias YA COMPLETADOS.
    day_close_level = close.groupby(day_key).last()
    day_open_level = open_.groupby(day_key).first()
    daily_ret_level = day_close_level / day_open_level - 1.0

    # shift(1) aqui es un desplazamiento hacia ADELANTE en el tiempo a nivel
    # de dia (usa dias estrictamente pasados), por lo que al mapear este
    # valor de vuelta a las barras intradia de un dia D, ese valor fue
    # calculado exclusivamente con dias anteriores a D. Ninguna barra de un
    # dia usa jamas el propio retorno final de ese mismo dia.
    daily_vol_level = daily_ret_level.rolling(vol_window, min_periods=vol_window).std().shift(1)
    daily_vol = day_key.map(daily_vol_level)

    # Ultima barra completa de la sesion: propiedad propia de la marca
    # temporal de la barra actual (hora fija de calendario), cero look-ahead.
    is_last_bar = df.index.hour == _HORA_ULTIMA_BARRA_SESION

    # El dia siguiente es habil si el dia actual es de lunes a jueves
    # (dayofweek 0-3): el dia siguiente cae entre martes y viernes, todos
    # habiles. Un viernes (4) queda excluido porque el siguiente es sabado.
    # Es aritmetica de calendario sobre la propia fecha de la barra actual,
    # no depende de ninguna barra futura.
    business_next_day = df.index.dayofweek <= 3

    entry_filter = intraday_ret <= (ret_k * daily_vol)
    entries = is_last_bar & business_next_day & entry_filter.fillna(False)
    entries = entries.fillna(False)

    # Agrupamos las barras por "ventana desde la ultima entrada" usando
    # cumsum/cumcount: ambos son operadores estrictamente causales (solo
    # usan la fila actual y las anteriores).
    entry_group = entries.cumsum()
    position_in_group = df.groupby(entry_group).cumcount()

    # ffill propaga hacia ADELANTE en el tiempo el ultimo precio de entrada
    # conocido (nunca usa un valor futuro): es lo opuesto de bfill.
    entry_price = close.where(entries).ffill()
    running_ret = close / entry_price - 1.0

    active_window = (entry_group > 0) & (position_in_group >= 1) & (position_in_group <= hold_bars)
    scheduled_exit = active_window & (position_in_group == hold_bars)
    stop_cond = running_ret <= (-sd_stop * daily_vol)
    stop_exit = active_window & stop_cond.fillna(False)

    exits = (scheduled_exit | stop_exit).fillna(False)

    out = pd.DataFrame(
        {
            "intraday_ret": intraday_ret,
            "daily_vol": daily_vol,
            "is_last_bar": is_last_bar.astype(float),
            "business_next_day": business_next_day.astype(float),
            "position_in_group": position_in_group.astype(float),
            "running_ret": running_ret,
        },
        index=df.index,
    )
    return out, entries, exits


def indicators(df, hold_bars, ret_k, sd_stop, vol_window):
    out, _, _ = _compute(df, hold_bars, ret_k, sd_stop, vol_window)
    return out


def generate_signals(df, hold_bars, ret_k, sd_stop, vol_window):
    _, entries, exits = _compute(df, hold_bars, ret_k, sd_stop, vol_window)
    entries = entries.astype(bool).reindex(df.index, fill_value=False)
    exits = exits.astype(bool).reindex(df.index, fill_value=False)
    return entries, exits