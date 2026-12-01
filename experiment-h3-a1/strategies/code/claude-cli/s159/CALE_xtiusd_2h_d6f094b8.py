import pandas as pd
import numpy as np
import math

# Hora (en la convención horaria del propio feed de datos) en la que cierra
# la barra de 2h que cubre el tramo final de la sesión de contado de EE. UU.
# Es un hecho de calendario del instrumento/timeframe, no un umbral numérico
# a optimizar, por eso se deja fijo y no entra en PARAM_SPACE.
CLOSE_BLOCK_HOUR = 20

PARAM_SPACE = {
    "n_ma": (5, 30, "int"),          # sesiones para la media móvil de cierres de sesión
    "n_ref": (5, 30, "int"),         # sesiones para la mediana de volumen de referencia
    "ratio_tics": (0.8, 2.5, "float"),  # múltiplo de la mediana de volumen exigido
    "hold_bars": (2, 16, "int"),     # barras de 2h que se mantiene la posición
    "weekday_start": (0, 3, "int"),  # día inicial del par de días operables (0=lunes ... 3=jueves -> par jueves-viernes)
}


def _session_context(df, n_ma, n_ref, ratio_tics):
    """Construye, a nivel de barra, los valores continuos derivados de las
    sesiones (días) ya cerradas: cierre y volumen de la sesión previa, su
    media móvil y su mediana de referencia. Todo se calcula con sesiones
    completas y luego se desplaza una sesión para que, en cualquier barra
    del día D, solo se vea información de D-1 hacia atrás.
    """
    day_key = pd.Series(df.index.normalize(), index=df.index)

    session_close = df['close'].groupby(day_key.values).last()
    session_volume = df['volume'].groupby(day_key.values).sum()
    session_close = session_close.sort_index()
    session_volume = session_volume.sort_index()

    ma_close = session_close.rolling(n_ma, min_periods=n_ma).mean()
    median_vol = session_volume.rolling(n_ref, min_periods=n_ref).median()

    # Desplazo una sesión: lo que en el día D se conoce es la sesión D-1.
    prev_close_by_day = session_close.shift(1)
    prev_ma_by_day = ma_close.shift(1)
    prev_volume_by_day = session_volume.shift(1)
    prev_median_vol_by_day = median_vol.shift(1)

    prev_close_bar = day_key.map(prev_close_by_day)
    prev_ma_bar = day_key.map(prev_ma_by_day)
    prev_volume_bar = day_key.map(prev_volume_by_day)
    prev_median_vol_bar = day_key.map(prev_median_vol_by_day)

    vol_ratio = prev_volume_bar / prev_median_vol_bar

    return prev_close_bar, prev_ma_bar, prev_volume_bar, prev_median_vol_bar, vol_ratio


def indicators(df, n_ma, n_ref, ratio_tics, hold_bars, weekday_start):
    prev_close_bar, prev_ma_bar, prev_volume_bar, prev_median_vol_bar, vol_ratio = _session_context(
        df, n_ma, n_ref, ratio_tics
    )

    weekday = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(index=df.index)
    out['prev_session_close'] = prev_close_bar
    out['prev_session_ma_close'] = prev_ma_bar
    out['prev_session_volume'] = prev_volume_bar
    out['prev_session_median_volume'] = prev_median_vol_bar
    out['prev_session_vol_ratio'] = vol_ratio
    out['bar_weekday'] = weekday
    out['bar_hour'] = hour
    return out


def generate_signals(df, n_ma, n_ref, ratio_tics, hold_bars, weekday_start):
    ind = indicators(df, n_ma, n_ref, ratio_tics, hold_bars, weekday_start)

    # Contexto de la sesión previa ya cerrada: concesión de precio (cierre
    # por debajo de su media) y flujo de cobertura presente (volumen de
    # tics por encima de ratio_tics veces la mediana de referencia).
    cond_price = ind['prev_session_close'] < ind['prev_session_ma_close']
    cond_vol = ind['prev_session_volume'] > (ratio_tics * ind['prev_session_median_volume'])

    # Único dato de la sesión en curso permitido: el día de la semana y la
    # hora de la propia barra (ambos conocidos en el instante de formación
    # de la barra, no requieren ver barras futuras).
    target_days = [weekday_start, weekday_start + 1]
    is_target_weekday = ind['bar_weekday'].isin(target_days)
    is_close_block = ind['bar_hour'] == CLOSE_BLOCK_HOUR

    entries = is_target_weekday & is_close_block & cond_price & cond_vol
    entries = entries.fillna(False).astype(bool)

    # Salida puramente temporal: hold_bars barras de 2h después de la entrada.
    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits