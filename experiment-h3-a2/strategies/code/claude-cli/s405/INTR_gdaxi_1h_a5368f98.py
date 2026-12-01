import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vent_vol": (24, 360, "int"),
    "ultimas_barras": (1, 5, "int"),
    "k_desplaz": (0.3, 2.5, "float"),
    "ma_tendencia": (60, 600, "int"),
    "hold_bars": (1, 6, "int"),
}

# Constantes de calendario de la sesión europea (horas, no se calculan a partir
# de los datos: son un hecho conocido del horario de Xetra, no un parámetro
# libre ni una estadística de la serie completa).
_SESSION_OPEN_HOUR = 7
_SESSION_CLOSE_HOUR = 16


def indicators(df, vent_vol, ultimas_barras, k_desplaz, ma_tendencia, hold_bars):
    close = df["close"]

    # Retorno logaritmico barra a barra (solo usa la barra actual y la anterior).
    log_ret = np.log(close).diff()

    # Hora de calendario de cada barra (propiedad de la propia barra, no del futuro).
    hour = pd.Series(df.index.hour, index=df.index)

    # Fecha de sesion para agrupar barras del mismo dia.
    session_date = pd.Series(df.index.date, index=df.index)

    # Precio de apertura de la sesion: el primer cierre cronologico de cada dia.
    # transform('first') solo propaga el valor del primer registro del grupo,
    # que siempre es anterior o igual en el tiempo a cualquier otra barra del
    # mismo grupo, por lo que no incorpora informacion futura.
    session_open_price = close.groupby(session_date).transform("first")

    # Desplazamiento acumulado de la sesion en curso hasta la barra actual.
    cumret_session = np.log(close / session_open_price)

    # Volatilidad horaria reciente (rolling hacia atras, sin centrar).
    vol_roll = log_ret.rolling(vent_vol, min_periods=vent_vol).std()

    # Desplazamiento normalizado por la volatilidad propia de la ventana.
    desplaz_norm = cumret_session / vol_roll.replace(0.0, np.nan)

    # Tendencia estructural.
    ma_trend = close.rolling(ma_tendencia, min_periods=ma_tendencia).mean()

    # Tramo final de la sesion europea, definido por hora de reloj (ancho,
    # determinado solo por el timestamp de la propia barra, nunca por el
    # numero total de barras de la sesion, que no se conoce hasta que esta
    # termina).
    inicio_tramo = _SESSION_CLOSE_HOUR - ultimas_barras
    en_tramo_final = (
        (hour >= inicio_tramo)
        & (hour < _SESSION_CLOSE_HOUR)
        & (hour >= _SESSION_OPEN_HOUR)
    ).astype(float)

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "cumret_session": cumret_session,
            "vol_roll": vol_roll,
            "desplaz_norm": desplaz_norm,
            "ma_trend": ma_trend,
            "hour": hour.astype(float),
            "en_tramo_final": en_tramo_final,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vent_vol, ultimas_barras, k_desplaz, ma_tendencia, hold_bars):
    ind = indicators(df, vent_vol, ultimas_barras, k_desplaz, ma_tendencia, hold_bars)

    cond_tramo = ind["en_tramo_final"] > 0.5
    cond_desplaz = ind["desplaz_norm"] < -k_desplaz
    cond_tendencia = df["close"] > ind["ma_trend"]

    entries = (cond_tramo & cond_desplaz & cond_tendencia).fillna(False)
    entries = entries.astype(bool)

    # Salida puramente temporal: hold_bars barras despues de cada entrada.
    # shift(hold_bars) mira hacia atras en el tiempo (entradas pasadas), por
    # lo que no utiliza informacion futura.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits