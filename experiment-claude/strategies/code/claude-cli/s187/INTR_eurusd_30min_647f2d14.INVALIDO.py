import numpy as np
import pandas as pd

PARAM_SPACE = {
    "pre_bars": (2, 12, "int"),        # nº de barras de 30min que forman la ventana previa al fixing
    "umbral_desp": (0.1, 1.5, "float"),  # umbral de desplazamiento normalizado por ATR diario
    "atr_n": (5, 30, "int"),           # nº de días para el ATR diario (calculado hasta el día anterior)
    "hold_bars": (1, 12, "int"),       # nº de barras de 30min que se mantiene la posición como máximo
}


def _london_close_time(index):
    """Devuelve el índice convertido a hora de Londres, más 30min (hora de cierre de la barra)."""
    idx = index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    idx_london = idx.tz_convert("Europe/London")
    return idx_london + pd.Timedelta(minutes=30)


def _ny_close_time(index):
    """Devuelve el índice convertido a hora de Nueva York, más 30min (hora de cierre de la barra)."""
    idx = index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    idx_ny = idx.tz_convert("America/New_York")
    return idx_ny + pd.Timedelta(minutes=30)


def _daily_atr_lagged(df, atr_n):
    """ATR diario calculado con barras agregadas y desplazado 1 día (solo usa días ya cerrados)."""
    daily = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(subset=["close"])
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    # se desplaza 1 día: el valor asignado al día D es el ATR calculado con datos hasta D-1
    return atr_daily.shift(1)


def _map_daily_to_intraday(daily_series, intraday_index):
    """Reasigna una serie diaria (indexada por día) a un índice intradía, sin usar el día actual."""
    day_keys = intraday_index.normalize()
    mapped = daily_series.reindex(day_keys)
    mapped.index = intraday_index
    return mapped


def _core(df, pre_bars, umbral_desp, atr_n, hold_bars):
    close = df["close"]

    # barra cuyo cierre coincide con el fixing de las 16:00 hora de Londres
    london_close = _london_close_time(df.index)
    is_fix_bar = (london_close.hour == 16) & (london_close.minute == 0)
    is_fix_bar = pd.Series(is_fix_bar, index=df.index)

    # referencia de precio al inicio de la ventana previa al fixing (solo pasado)
    close_inicio_ventana = close.shift(pre_bars)

    # ATR diario, calculado únicamente con días ya cerrados (hasta el día anterior)
    atr_daily_lagged = _daily_atr_lagged(df, atr_n)
    atr_for_bar = _map_daily_to_intraday(atr_daily_lagged, df.index)

    # desplazamiento de la ventana previa al fixing, normalizado por ATR diario
    displacement = (close - close_inicio_ventana) / atr_for_bar
    displacement = displacement.where(is_fix_bar)  # solo tiene sentido evaluado en la barra de fixing

    # barra de cierre forzoso: fin de la sesión americana (16:00 hora de Nueva York)
    ny_close = _ny_close_time(df.index)
    forced_close_bar = (ny_close.hour == 16) & (ny_close.minute == 0)
    forced_close_bar = pd.Series(forced_close_bar, index=df.index)

    return close, is_fix_bar, close_inicio_ventana, atr_for_bar, displacement, forced_close_bar


def indicators(df, pre_bars, umbral_desp, atr_n, hold_bars):
    close, is_fix_bar, close_inicio_ventana, atr_for_bar, displacement, forced_close_bar = _core(
        df, pre_bars, umbral_desp, atr_n, hold_bars
    )

    out = pd.DataFrame(index=df.index)
    out["is_fix_bar"] = is_fix_bar.astype(float)
    out["close_inicio_ventana"] = close_inicio_ventana
    out["atr_daily_lagged"] = atr_for_bar
    out["displacement"] = displacement
    out["forced_close_bar"] = forced_close_bar.astype(float)
    out["displacement_below_threshold"] = (displacement < -umbral_desp).astype(float)
    return out


def generate_signals(df, pre_bars, umbral_desp, atr_n, hold_bars):
    close, is_fix_bar, close_inicio_ventana, atr_for_bar, displacement, forced_close_bar = _core(
        df, pre_bars, umbral_desp, atr_n, hold_bars
    )

    n = len(df)

    # condición de entrada evaluada en la barra de fixing (desplazamiento bajista anómalo)
    entry_condition_at_fix = (displacement < -umbral_desp).fillna(False)

    # se entra en la apertura de la barra SIGUIENTE al cierre del fixing
    entries = entry_condition_at_fix.shift(1).fillna(False).astype(bool)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    close_inicio_arr = close_inicio_ventana.to_numpy()
    forced_arr = forced_close_bar.to_numpy()

    # posición (índice) de la última entrada conocida hasta cada barra (causal, solo ffill hacia adelante)
    entry_positions = pd.Series(np.where(entries_arr, np.arange(n), np.nan), index=df.index)
    last_entry_pos = entry_positions.ffill()
    has_entry = ~last_entry_pos.isna()
    bars_since_entry = np.where(has_entry, np.arange(n) - last_entry_pos.to_numpy(), -1)

    # nivel de referencia (close_inicio_ventana) de la última entrada conocida, propagado hacia adelante
    ref_series = pd.Series(np.where(entries_arr, close_inicio_arr, np.nan), index=df.index).ffill()
    ref_arr = ref_series.to_numpy()

    after_entry = has_entry.to_numpy() & (bars_since_entry > 0)

    # salida 1: se cumplió el nº máximo de barras en la posición
    hold_exit = after_entry & (bars_since_entry == hold_bars)

    # salida 2: el precio recupera el nivel previo al desplazamiento (reversión completa del fixing)
    recover_exit = after_entry & (close_arr >= ref_arr)

    # salida 3: cierre forzoso al final de la sesión americana del mismo día
    forced_exit = after_entry & forced_arr

    exits = pd.Series(hold_exit | recover_exit | forced_exit, index=df.index).astype(bool)

    return entries, exits