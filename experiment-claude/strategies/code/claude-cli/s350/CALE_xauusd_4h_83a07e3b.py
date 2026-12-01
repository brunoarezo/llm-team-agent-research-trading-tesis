import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (5, 60, "int"),
    "max_week_ret": (1.0, 8.0, "float"),
    "hold_bars": (1, 12, "int"),
    "stop_pct": (0.5, 10.0, "float"),
}


def _build_core(df, trend_len, max_week_ret, hold_bars, stop_pct):
    """Construye todas las series intermedias usando solo información
    disponible en la barra actual o en barras pasadas (shift(1), ffill,
    rolling estándar, cumsum/cumcount en orden cronológico). No se usa
    shift(-1), rolling(center=True), bfill, interpolate ni estadísticos
    sobre la serie completa."""
    close = df["close"]
    idx = df.index

    weekday = pd.Series(idx.weekday, index=idx)
    dates = pd.Series(idx.normalize(), index=idx)
    prev_weekday = weekday.shift(1)
    prev_dates = dates.shift(1)

    # Régimen de tendencia del metal (estrictamente pasado+actual).
    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    # Viernes y "primer bar de un viernes nuevo" -- usa solo shift(1) (pasado).
    is_friday = weekday == 4
    is_new_friday = is_friday & (prev_weekday != 4)

    # Valor del cierre mientras es viernes; ffill es causal (solo propaga
    # hacia adelante valores ya conocidos, nunca mira al futuro).
    friday_close_raw = close.where(is_friday)
    last_friday_close = friday_close_raw.ffill()

    # Cierre del viernes anterior: se toma el valor que "last_friday_close"
    # tenía JUSTO ANTES de que empezara a actualizarse el viernes actual
    # (shift(1) evaluado únicamente en el primer bar de cada viernes nuevo),
    # y se propaga (ffill) durante toda la semana siguiente. Es 100% pasado.
    prev_friday_snapshot = last_friday_close.shift(1).where(is_new_friday)
    prev_friday_close = prev_friday_snapshot.ffill()

    week_ret_pct = (close / prev_friday_close - 1.0) * 100.0

    # Reapertura de semana: salto de más de 1 día calendario respecto a la
    # barra anterior (fin de semana cruzado). Usa solo la barra actual y la
    # anterior (shift(1)), nunca la siguiente.
    day_gap = (dates - prev_dates).dt.days
    is_week_reopen = day_gap > 1

    reopen_id = is_week_reopen.cumsum()
    bars_since_reopen = (reopen_id.groupby(reopen_id).cumcount() + 1).astype(float)

    # Condición de entrada (viernes, régimen no bajista, semana no
    # sobrepagada). Todas las series usadas son pasado/presente.
    entries_raw = is_friday & (close > sma_trend) & (week_ret_pct < max_week_ret)
    entries_raw = entries_raw.fillna(False)

    # Precio de referencia de la última entrada activa (ffill causal) para
    # el stop de protección.
    entry_price_ref = close.where(entries_raw).ffill()

    return {
        "sma_trend": sma_trend,
        "week_ret_pct": week_ret_pct,
        "prev_friday_close": prev_friday_close,
        "bars_since_reopen": bars_since_reopen,
        "entry_price_ref": entry_price_ref,
        "is_friday": is_friday.astype(float),
        "is_week_reopen": is_week_reopen.astype(float),
        "entries_raw": entries_raw.astype(float),
    }


def indicators(df, trend_len, max_week_ret, hold_bars, stop_pct):
    core = _build_core(df, trend_len, max_week_ret, hold_bars, stop_pct)
    return pd.DataFrame(core, index=df.index)


def generate_signals(df, trend_len, max_week_ret, hold_bars, stop_pct):
    core = _build_core(df, trend_len, max_week_ret, hold_bars, stop_pct)
    close = df["close"]

    entries = core["entries_raw"] > 0.5

    stop_trigger = close < core["entry_price_ref"] * (1.0 - stop_pct / 100.0)
    stop_trigger = stop_trigger.fillna(False)

    hold_trigger = core["bars_since_reopen"] == hold_bars

    exits = (hold_trigger | stop_trigger).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits