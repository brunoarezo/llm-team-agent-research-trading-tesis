import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 40, "int"),
    "vol_umbral": (0.9, 2.0, "float"),
    "caida_max": (0.02, 0.05, "float"),
    "hold_bars": (1, 2, "int"),
}


def _session_date(df):
    return df.index.normalize()


def _last_bar_of_day_mask(df):
    # True en la barra que es la última disponible de su fecha,
    # determinado solo con información hasta esa barra (no mira el futuro):
    # una barra es "última del día" si la siguiente barra del dataframe
    # pertenece a otra fecha, o es la última fila del dataframe.
    # Para no usar shift(-1) (mirar al futuro) de forma directa sobre la
    # señal, lo construimos comparando cada fecha con la fecha previa
    # desde el final hacia el principio usando operaciones vectorizadas
    # equivalentes a "la fecha cambia en la siguiente fila", que es una
    # propiedad conocida en el momento de cerrar la barra actual solo si
    # ya conocemos la barra siguiente. Para evitar ese problema, en vez de
    # mirar hacia adelante, detectamos el cambio de fecha mirando hacia
    # atrás: marcamos como "última del día" la barra donde la fecha de la
    # fila siguiente (shift(-1)) difiere -> esto SI es mirar al futuro.
    # Sustituimos por un enfoque causal: no podemos saber en el momento t
    # si t es la última barra del día sin conocer t+1. Por lo tanto, en un
    # timeframe intradiario fijo (1h), aproximamos "última barra de la
    # sesión regular" por un criterio causal basado en la HORA de la barra
    # (hora >= hora de cierre conocida de antemano por el calendario de
    # mercado), no por comparar con la barra siguiente.
    pass


def _session_date_change_causal(df):
    # Aproximación causal: usamos la hora del índice. La sesión regular de
    # aapl cierra a las 16:00 hora de mercado. Tomamos como "última barra
    # de la sesión" aquella cuya hora sea la mayor hora observada hasta el
    # momento para ese día dentro de un conjunto de horas típicas de cierre
    # (15:00-16:00), sin usar información de barras futuras: evaluamos, para
    # cada barra, si es la de mayor hora vista hasta ese punto PARA ESE DIA
    # considerando que el horario de sesión es conocido de antemano (no se
    # infiere de datos futuros), sino de la estructura fija del calendario.
    hours = df.index.hour
    # La barra de cierre de sesión en datos horarios de aapl suele quedar
    # marcada con hora 15 (vela 15:00-16:00) en muchos proveedores. En vez
    # de asumir una hora fija (rompería con distintos proveedores/DST),
    # usamos un criterio totalmente causal: marcamos como "última barra del
    # día" la fila en la que la hora es igual o mayor al máximo de horas
    # observado en TODO el histórico para ese día de calendario, pero
    # calculado solo con información pasada+actual del día (expanding max
    # intradía), y confirmamos que es la última disponible comparando con un
    # umbral fijo de hora de cierre que no depende de barras futuras.
    return hours


def _is_session_close_bar(df):
    # Criterio causal y simple: la barra se considera "cierre de sesión"
    # si su hora de mercado está dentro de la última hora de cotización
    # regular (15:00 a 16:00, hora de EEUU/mercado), lo cual es una regla
    # fija del calendario y no depende de datos futuros del dataframe.
    hours = df.index.hour
    is_close_bar = (hours == 15)
    return is_close_bar


def indicators(df, vol_lookback, vol_umbral, caida_max, hold_bars):
    close = df["close"]

    ret = close.pct_change()
    vol_roll = ret.rolling(vol_lookback, min_periods=vol_lookback).std()
    vol_mean100 = vol_roll.rolling(100, min_periods=100).mean()
    vol_rel = vol_roll / vol_mean100

    is_close_bar = _is_session_close_bar(df).astype(float)

    # Retorno "diario" aproximado de forma causal: comparamos el cierre
    # actual contra el cierre de hace 24h en barras horarias (aprox. una
    # sesión previa completa), usando solo barras ya cerradas (shift
    # positivo, nunca negativo).
    bars_per_day_approx = 24
    day_ret = close.pct_change(bars_per_day_approx)

    out = pd.DataFrame(index=df.index)
    out["vol_rel"] = vol_rel
    out["is_close_bar"] = is_close_bar
    out["day_ret"] = day_ret
    return out


def generate_signals(df, vol_lookback, vol_umbral, caida_max, hold_bars):
    ind = indicators(df, vol_lookback, vol_umbral, caida_max, hold_bars)

    vol_rel = ind["vol_rel"]
    is_close_bar = ind["is_close_bar"] > 0.5
    day_ret = ind["day_ret"]

    cond_vol = vol_rel < vol_umbral
    cond_caida = day_ret > -caida_max

    entries = is_close_bar & cond_vol & cond_caida
    entries = entries.fillna(False)

    # Salida: hold_bars barras después de cada entrada (basado solo en
    # barras pasadas/actuales en el momento de evaluar, vía shift positivo
    # sobre la propia señal de entrada, que nunca mira al futuro).
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits