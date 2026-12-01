import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),      # ventana (en sesiones diarias) del ATR
    "drop_mult": (0.25, 3.0, "float"),  # umbral de caída = drop_mult * ATR
    "stop_mult": (0.5, 4.0, "float"),   # stop = stop_mult * ATR desde la entrada
    "vol_lookback": (5, 20, "int"),     # nº de sesiones para la mediana de volumen de apertura
}


def _build_context(df, atr_period, drop_mult, stop_mult, vol_lookback):
    """
    Calcula, de forma estrictamente causal, todas las series intermedias
    necesarias: cierre del viernes, ATR "conocido" al cierre de la sesión
    previa, mediana de volumen de apertura de las últimas N sesiones y el
    nivel de stop. Nada aquí usa información posterior a la barra actual:
    los agregados diarios de una sesión sólo se emplean para sesiones
    POSTERIORES (via .shift(1)), nunca para la propia sesión en curso.
    """
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Clave de sesión (fecha, sin hora) y día de la semana como Series
    # alineadas al índice de df.
    date_key = pd.Series(idx.normalize(), index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)

    # Primera barra de cada sesión: compara con la barra anterior (pasado).
    is_first_bar = date_key.ne(date_key.shift(1))
    is_monday = dow.eq(0)
    is_monday_open = is_monday & is_first_bar

    # Agregados por sesión (día). Cada valor sólo resume SU PROPIO día;
    # el leakage se evita porque, más abajo, sólo se consumen desplazados
    # una sesión hacia atrás (.shift(1)) antes de mapearlos de vuelta.
    grp = date_key
    daily_close = close.groupby(grp).last()
    daily_high = high.groupby(grp).max()
    daily_low = low.groupby(grp).min()
    daily_open_vol = volume.groupby(grp).first()

    prev_daily_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()
    vol_median_daily = daily_open_vol.rolling(vol_lookback, min_periods=vol_lookback).median()

    # Valores "conocidos" al cierre de la sesión previa (viernes respecto
    # al lunes), desplazados un día en el índice diario antes de mapear.
    prev_close_map = daily_close.shift(1)
    atr_prev_map = atr_daily.shift(1)
    vol_median_prev_map = vol_median_daily.shift(1)

    prev_close = date_key.map(prev_close_map)
    atr_prev = date_key.map(atr_prev_map)
    vol_median_prev = date_key.map(vol_median_prev_map)

    price_drop = prev_close - close
    drop_threshold = drop_mult * atr_prev

    entry_cond = (
        is_monday_open
        & (price_drop > drop_threshold)
        & (volume > vol_median_prev)
    ).fillna(False)

    # Precio y ATR "de entrada" propagados hacia adelante sólo mientras
    # dura la posición (se reinicia cada semana porque el forzado de
    # fin de sesión, más abajo, cierra la posición antes del siguiente
    # lunes).
    entry_price = close.where(entry_cond).ffill()
    atr_at_entry = atr_prev.where(entry_cond).ffill()
    stop_level = entry_price - stop_mult * atr_at_entry

    ctx = pd.DataFrame(
        {
            "prev_close": prev_close,
            "atr": atr_prev,
            "vol_median_prev": vol_median_prev,
            "price_drop": price_drop,
            "drop_threshold": drop_threshold,
            "stop_level": stop_level,
            "entry_price": entry_price,
        },
        index=idx,
    )

    return ctx, entry_cond, is_monday


def indicators(df, atr_period, drop_mult, stop_mult, vol_lookback):
    ctx, _, _ = _build_context(df, atr_period, drop_mult, stop_mult, vol_lookback)
    return ctx


def generate_signals(df, atr_period, drop_mult, stop_mult, vol_lookback):
    ctx, entry_cond, is_monday = _build_context(
        df, atr_period, drop_mult, stop_mult, vol_lookback
    )

    close = df["close"]

    reversion_exit = is_monday & (close >= ctx["prev_close"])
    stop_exit = is_monday & (close <= ctx["stop_level"])
    # Cierre forzado: en cuanto la sesión deja de ser lunes, se fuerza la
    # salida (aproximación causal de "cerrar al cierre del lunes": sin
    # mirar la barra siguiente no se puede saber cuál es la última barra
    # exacta del día, así que el cierre se garantiza como muy tarde en la
    # primera barra que ya no es lunes).
    forced_exit = ~is_monday

    entries = entry_cond.fillna(False)
    exits = (reversion_exit | stop_exit | forced_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits