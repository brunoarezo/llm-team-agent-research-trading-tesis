import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_plano": (0.1, 1.5, "float"),
    "hora_entrada": (7, 20, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_atr": (0.3, 3.0, "float"),
}

# Ventana fija de la sesion asiatica: barras de 00:00 a 06:00 UTC.
# La barra con hour==_ASIAN_END_HOUR es la ultima en cerrar (cierre a las 06:00).
_ASIAN_START_HOUR = 0
_ASIAN_END_HOUR = 5
_ATR_DAILY_PERIOD = 14
_ATR_INTRADAY_PERIOD = 20


def _intraday_true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _intraday_atr(df, period):
    tr = _intraday_true_range(df)
    return tr.rolling(period, min_periods=period).mean()


def _daily_atr_prev(df):
    # ATR diario de 14 dias, calculado SOLO con dias ya cerrados y
    # desplazado un dia adicional para que, durante el dia "D", solo se
    # use informacion conocida hasta el cierre del dia "D-1".
    daily_high = df["high"].resample("1D").max()
    daily_low = df["low"].resample("1D").min()
    daily_close = df["close"].resample("1D").last()
    prev_close = daily_close.shift(1)
    tr_daily = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr_daily.rolling(_ATR_DAILY_PERIOD, min_periods=_ATR_DAILY_PERIOD).mean()
    return atr14.shift(1)


def _asian_session_return_abs(df):
    # Retorno absoluto de la sesion asiatica, disponible (causal) solo a
    # partir de la barra que cierra la sesion (hour == _ASIAN_END_HOUR) y
    # mantenido constante el resto del dia mediante ffill dentro de cada dia.
    day = df.index.normalize()
    hour = df.index.hour

    open_marker = df["open"].where(hour == _ASIAN_START_HOUR)
    close_marker = df["close"].where(hour == _ASIAN_END_HOUR)

    open_ff = open_marker.groupby(day).ffill()
    close_ff = close_marker.groupby(day).ffill()

    return (close_ff - open_ff).abs()


def indicators(df, umbral_plano, hora_entrada, hold_bars, tp_atr):
    day = pd.Series(df.index.normalize(), index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    asian_return_abs = _asian_session_return_abs(df)
    atr_daily_prev = _daily_atr_prev(df)
    atr_daily_prev_h = day.map(atr_daily_prev)
    threshold_plano = umbral_plano * atr_daily_prev_h / 3.0
    atr_intraday = _intraday_atr(df, _ATR_INTRADAY_PERIOD)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour.astype(float)
    out["asian_return_abs"] = asian_return_abs
    out["atr_daily_prev"] = atr_daily_prev_h
    out["threshold_plano"] = threshold_plano
    out["flat_session_margin"] = threshold_plano - asian_return_abs
    out["atr_intraday_20"] = atr_intraday
    return out


def generate_signals(df, umbral_plano, hora_entrada, hold_bars, tp_atr):
    n = len(df)
    hour = df.index.hour

    asian_return_abs = _asian_session_return_abs(df)
    atr_daily_prev = _daily_atr_prev(df)
    day = pd.Series(df.index.normalize(), index=df.index)
    atr_daily_prev_h = day.map(atr_daily_prev)
    threshold_plano = umbral_plano * atr_daily_prev_h / 3.0

    flat_session = (asian_return_abs < threshold_plano).fillna(False)
    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)

    entries = (is_entry_hour & flat_session).astype(bool)

    # Salida por tiempo: exactamente hold_bars barras despues de cada entrada.
    hold_exit = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada por take-profit sobre el ATR intradia (20 barras).
    atr_intraday = _intraday_atr(df, _ATR_INTRADAY_PERIOD)
    entry_price = df["close"].where(entries).ffill()

    entry_pos = pd.Series(
        np.where(entries.values, np.arange(n), np.nan), index=df.index
    )
    last_entry_pos = entry_pos.ffill()
    bars_since_entry = np.arange(n) - last_entry_pos.values
    in_open_window = (
        (bars_since_entry >= 1)
        & (bars_since_entry <= hold_bars)
        & (~np.isnan(last_entry_pos.values))
    )

    price_gain = df["close"] - entry_price
    tp_level = tp_atr * atr_intraday
    tp_exit = ((price_gain > tp_level) & in_open_window).fillna(False)

    exits = (hold_exit | tp_exit).astype(bool)

    return entries, exits