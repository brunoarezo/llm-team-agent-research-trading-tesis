import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "periodo": (5, 30, "int"),        # ventana (en dias) del ATR diario
    "q": (0.1, 1.5, "float"),         # umbral de caida vs ATR para entrar (multiplo de ATR)
    "vol_lookback": (5, 40, "int"),   # sesiones pasadas para la media de volumen por hora del dia
    "t": (0.3, 2.5, "float"),         # umbral de toma de beneficio (multiplo de ATR)
    "hold_bars": (1, 4, "int"),       # barras de 30min tras la reapertura antes de forzar salida
}


def _session_bar_number(idx):
    """Numero de barra dentro de la sesion (1,2,3,...), causal: solo cuenta
    filas ya vistas del mismo dia (cumcount no usa filas futuras)."""
    dates = pd.Series(idx.normalize(), index=idx)
    bar_num = dates.groupby(dates).cumcount() + 1
    return bar_num


def _daily_atr_lagged(df, periodo):
    """ATR(periodo) diario, retrasado un dia completo para que el valor
    asignado a la sesion D solo dependa de datos hasta D-1 (nada de la
    sesion en curso, que aun no ha cerrado)."""
    daily_high = df["high"].resample("D").max()
    daily_low = df["low"].resample("D").min()
    daily_close = df["close"].resample("D").last()
    valid = daily_close.notna()
    daily_high = daily_high[valid]
    daily_low = daily_low[valid]
    daily_close = daily_close[valid]

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    min_p = max(2, periodo // 2)
    atr = tr.rolling(periodo, min_periods=min_p).mean()
    atr_lagged = atr.shift(1)  # solo usa hasta el dia D-1 -> disponible al abrir el dia D
    return atr_lagged


def _map_daily_to_intraday(df, daily_series):
    day_key = pd.Series(df.index.normalize(), index=df.index)
    return day_key.map(daily_series)


def indicators(df, periodo, q, vol_lookback, t, hold_bars):
    out = pd.DataFrame(index=df.index)

    close = df["close"]
    volume = df["volume"]

    # apertura de la sesion europea del dia (primer valor del dia, conocido
    # desde la primera barra en adelante -> no es informacion futura)
    day_key = pd.Series(df.index.normalize(), index=df.index)
    session_open = df.groupby(day_key)["open"].transform("first")
    out["session_open"] = session_open

    # retorno acumulado (en precio) desde la apertura hasta la barra actual
    out["intraday_change"] = close - session_open

    # ATR diario, retrasado un dia, proyectado sobre cada barra de 30min
    atr_daily_lagged = _daily_atr_lagged(df, periodo)
    atr_intraday = _map_daily_to_intraday(df, atr_daily_lagged)
    out["atr_intraday"] = atr_intraday

    # volumen medio de esta misma hora del dia en las ultimas vol_lookback
    # sesiones (excluyendo la barra actual via shift(1) -> solo pasado)
    time_key = df.index.strftime("%H:%M")
    min_p = max(2, vol_lookback // 4)
    vol_avg = (
        volume.groupby(time_key)
        .transform(lambda s: s.rolling(vol_lookback, min_periods=min_p).mean().shift(1))
    )
    out["vol_avg_same_hour"] = vol_avg

    # numero de barra dentro de la sesion (1 = apertura, causal)
    bar_number = _session_bar_number(df.index)
    out["bar_number_in_session"] = bar_number

    # ultima barra de la sesion de contado (17:00-17:30 hora Xetra) via reloj
    # propio de la barra -> no depende de filas futuras
    is_last_bar = (df.index.hour == 17) & (df.index.minute == 0)
    out["is_last_bar"] = is_last_bar.astype(int)

    # precio de referencia de entrada = ultimo cierre de sesion previo,
    # propagado hacia adelante (ffill = solo pasado, nunca bfill)
    last_bar_close = close.where(is_last_bar)
    entry_ref = last_bar_close.ffill()
    out["entry_ref"] = entry_ref

    out["entry_threshold"] = -q * atr_intraday
    out["profit_threshold"] = t * atr_intraday
    out["forced_exit_bar"] = (bar_number == hold_bars).astype(int)

    return out


def generate_signals(df, periodo, q, vol_lookback, t, hold_bars):
    ind = indicators(df, periodo, q, vol_lookback, t, hold_bars)

    close = df["close"]
    volume = df["volume"]

    is_last_bar = ind["is_last_bar"].astype(bool)
    intraday_change = ind["intraday_change"]
    atr_intraday = ind["atr_intraday"]
    vol_avg = ind["vol_avg_same_hour"]
    bar_number = ind["bar_number_in_session"]
    entry_ref = ind["entry_ref"]

    debilidad_forzada = intraday_change < (-q * atr_intraday)
    volumen_alto = volume > vol_avg

    entries = is_last_bar & debilidad_forzada & volumen_alto
    entries = entries.fillna(False)

    # salida forzada exactamente en la barra hold_bars de la sesion siguiente
    forced_exit = bar_number == hold_bars

    # salida anticipada si el retorno desde la entrada supera +t*ATR, solo
    # dentro de la ventana de holding (desde la apertura hasta hold_bars)
    en_ventana = bar_number <= hold_bars
    profit_reached = (close - entry_ref) > (t * atr_intraday)
    salida_anticipada = en_ventana & profit_reached

    exits = forced_exit | salida_anticipada
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)