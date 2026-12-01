import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dias_flujo_mask": (1, 31, "int"),   # bitmask Lun=1,Mar=2,Mie=4,Jue=8,Vie=16
    "tendencia_n": (5, 60, "int"),        # nº de sesiones diarias para la media de tendencia
    "umbral_ret": (0.0, 0.02, "float"),   # retorno máximo ya corrido en la sesión para entrar
    "stop_atr": (0.5, 5.0, "float"),      # múltiplo de ATR14 para la salida forzada
}


def indicators(df, dias_flujo_mask, tendencia_n, umbral_ret, stop_atr):
    date = df.index.normalize()
    date_s = pd.Series(date, index=df.index)

    # posición de la barra dentro de la sesión del día (solo usa el calendario de
    # timestamps, no precios futuros): nº de barras ya transcurridas hoy y nº total
    # de barras que tendrá la sesión (estructura horaria fija, no dato de mercado).
    bar_idx = df.groupby(date).cumcount()
    day_size = df.groupby(date)['close'].transform('size')
    bars_to_end = (day_size - 1 - bar_idx).astype(float)  # 0=última barra, 1=penúltima, 2=antepenúltima

    dow = date.dayofweek.to_numpy().astype(float)  # 0=lunes ... 4=viernes

    # cierre diario y media de tendencia sobre barras diarias YA CERRADAS
    daily_close = df.groupby(date)['close'].last()
    trend_ma_daily = daily_close.rolling(tendencia_n, min_periods=tendencia_n).mean()
    prev_day_close = daily_close.shift(1)     # cierre de la sesión previa completa
    prev_trend_ma = trend_ma_daily.shift(1)   # media de tendencia conocida al cierre de esa sesión previa

    prev_day_close_bc = date_s.map(prev_day_close)
    prev_trend_ma_bc = date_s.map(prev_trend_ma)

    # retorno acumulado de la sesión en curso hasta la barra cerrada actual
    session_open = df.groupby(date)['open'].transform('first')
    intraday_ret = df['close'] / session_open - 1.0

    # ATR de 14 barras (2h), solo con datos ya cerrados hasta la barra actual
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out['bars_to_end'] = bars_to_end
    out['dow'] = dow
    out['prev_day_close'] = prev_day_close_bc
    out['prev_trend_ma'] = prev_trend_ma_bc
    out['session_open'] = session_open
    out['intraday_ret'] = intraday_ret
    out['atr14'] = atr14
    return out


def generate_signals(df, dias_flujo_mask, tendencia_n, umbral_ret, stop_atr):
    ind = indicators(df, dias_flujo_mask, tendencia_n, umbral_ret, stop_atr)

    date = df.index.normalize()

    # día de la semana elegible según la máscara de bits (Lun=1,Mar=2,Mie=4,Jue=8,Vie=16)
    dow_bit = np.power(2.0, np.clip(ind['dow'].to_numpy(), 0, 4)).astype(np.int64)
    dia_flujo_ok = (dow_bit & int(dias_flujo_mask)) > 0
    dia_flujo_ok = pd.Series(dia_flujo_ok, index=df.index)

    trend_ok = ind['prev_day_close'] > ind['prev_trend_ma']
    ret_ok = ind['intraday_ret'] < umbral_ret

    # barra de entrada: dos tramos de 2h antes del cierre de la sesión (deja un
    # tramo intermedio para poder aplicar el stop antes de la salida programada)
    entry_bar_mask = ind['bars_to_end'] == 2
    # tramo intermedio (penúltima barra) donde se vigila el stop
    stop_bar_mask = ind['bars_to_end'] == 1
    # última barra de la sesión: salida programada del tramo de cierre
    last_bar_mask = ind['bars_to_end'] == 0

    valid_data = ind['prev_trend_ma'].notna() & ind['atr14'].notna()

    entries = dia_flujo_ok & entry_bar_mask & trend_ok & ret_ok & valid_data
    entries = entries.fillna(False)

    # precio y ATR de la barra de entrada, propagados al resto de la sesión de ese día
    entry_price_day = df['close'].where(entries).groupby(date).transform('max')
    entry_atr_day = ind['atr14'].where(entries).groupby(date).transform('max')
    has_entry_today = entry_price_day.notna()

    stop_level = entry_price_day - stop_atr * entry_atr_day
    stop_triggered = stop_bar_mask & has_entry_today & (df['low'] <= stop_level)

    scheduled_exit = last_bar_mask & has_entry_today

    exits = (stop_triggered | scheduled_exit).fillna(False)

    return entries, exits