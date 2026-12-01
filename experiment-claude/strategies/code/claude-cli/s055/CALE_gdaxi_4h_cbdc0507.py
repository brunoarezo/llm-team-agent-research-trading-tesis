import pandas as pd
import numpy as np

# =====================================================================
# Prima de reversion del lunes tras cierre debil del viernes (DAX, 4h)
#
# Tesis: la venta del viernes en indices europeos esta contaminada por
# reduccion de riesgo de fin de semana (flujo forzado por mandato, no por
# opinion de valor). Si el fin de semana pasa sin evento, esa presion se
# revierte el lunes al reconstruirse posiciones. Se entra largo al abrir
# la primera barra de la semana si el viernes (o ultimo dia habil previo)
# cerro debil en su tercio inferior de rango y con retorno negativo,
# condicionado a que la volatilidad realizada no este en zona de panico
# estructural (percentil alto de su propia historia).
#
# NOTA sobre causalidad: "cerrar al cierre de la ultima barra de 4h del
# martes" se implementa como "salir en la primera barra del dia siguiente
# al cumplirse el numero de dias de tenencia", porque saber que una barra
# es la ULTIMA del dia requiere ver la barra siguiente (shift(-1)), lo cual
# esta prohibido. Detectar el CAMBIO de dia comparando con la barra ANTERIOR
# (shift(1)) si es causal, y produce un retraso de como mucho una barra (4h)
# respecto al cierre exacto del martes, sin usar ninguna informacion futura.
# =====================================================================

PARAM_SPACE = {
    "range_ratio_thresh": (0.15, 0.50, "float"),
    "vol_lookback": (10, 60, "int"),
    "vol_percentile_thresh": (0.70, 0.98, "float"),
    "atr_mult": (0.5, 3.0, "float"),
    "hold_days": (1, 5, "int"),
}

_VOL_HIST_WINDOW = 250  # historia fija sobre la que se rankea la volatilidad
_ATR_PERIOD = 20        # ATR(20) segun la idea original


def _daily_aggregates(df):
    """Agrega a barras diarias usando solo datos ya cerrados de cada dia."""
    daily = df.resample("D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna(how="any")
    return daily


def _prev_day_stats(df):
    """
    Calcula, para cada dia de trading, el retorno y la posicion del cierre
    en el rango del dia HABIL ANTERIOR (shift(1) a nivel diario), y si ese
    dia es el primer dia habil tras un hueco de calendario (fin de semana u
    holiday). Todo se calcula a nivel diario con informacion ya completada
    y luego se traslada (map) a las barras de 4h del dia correspondiente,
    por lo que en ningun momento se usa informacion posterior a la barra
    actual.
    """
    daily = _daily_aggregates(df)

    day_return = (daily["close"] - daily["open"]) / daily["open"]
    range_span = (daily["high"] - daily["low"]).replace(0, np.nan)
    day_range_ratio = (daily["close"] - daily["low"]) / range_span

    # Valor del dia habil ANTERIOR, disponible integramente antes de que
    # abra el dia actual.
    prev_day_return = day_return.shift(1)
    prev_day_range_ratio = day_range_ratio.shift(1)

    gap_days = daily.index.to_series().diff().dt.days
    is_week_start_daily = (gap_days >= 3).fillna(False)

    day_key = pd.Series(df.index.normalize(), index=df.index)

    mapped_return = day_key.map(prev_day_return)
    mapped_range_ratio = day_key.map(prev_day_range_ratio)
    mapped_week_start = day_key.map(is_week_start_daily).fillna(False).astype(bool)

    return mapped_return, mapped_range_ratio, mapped_week_start, day_key


def indicators(df, range_ratio_thresh, vol_lookback, vol_percentile_thresh, atr_mult, hold_days):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- estadisticas del dia habil anterior (viernes tipicamente) -----
    daily_return_prev, daily_range_ratio_prev, is_week_start, day_key = _prev_day_stats(df)

    # --- volatilidad realizada intradia y su percentil historico -------
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_lookback, min_periods=vol_lookback).std()

    def _pct_rank(window):
        last = window[-1]
        if np.isnan(last):
            return np.nan
        return float((window < last).sum()) / float(len(window))

    vol_rank = realized_vol.rolling(_VOL_HIST_WINDOW, min_periods=_VOL_HIST_WINDOW).apply(
        _pct_rank, raw=True
    )

    # --- ATR(20) causal (usa solo la barra actual y anteriores) --------
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    # --- estructura de dias (solo comparaciones hacia atras) -----------
    is_new_day = (day_key != day_key.shift(1)).astype(float)
    day_id = is_new_day.cumsum()

    out = pd.DataFrame(index=df.index)
    out["daily_return_prev"] = daily_return_prev
    out["daily_range_ratio_prev"] = daily_range_ratio_prev
    out["is_week_start"] = is_week_start.astype(float)
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["atr20"] = atr20
    out["is_new_day"] = is_new_day
    out["day_id"] = day_id

    # parametros que solo afectan salidas se exponen tambien para poder
    # verificar que mueven algo continuo
    out["atr_mult_level"] = atr_mult * atr20
    out["hold_days_param"] = float(hold_days)

    return out


def generate_signals(df, range_ratio_thresh, vol_lookback, vol_percentile_thresh, atr_mult, hold_days):
    ind = indicators(df, range_ratio_thresh, vol_lookback, vol_percentile_thresh, atr_mult, hold_days)

    is_new_day = ind["is_new_day"].astype(bool)
    day_id = ind["day_id"]

    # Volatilidad conocida ANTES de que abra la barra actual: se usa el
    # percentil calculado hasta el cierre de la barra previa (shift(1)),
    # nunca el de la barra que se esta a punto de operar.
    vol_ok = ind["vol_rank"].shift(1) < vol_percentile_thresh

    weak_friday = (
        (ind["daily_return_prev"] < 0)
        & (ind["daily_range_ratio_prev"] < range_ratio_thresh)
    )

    entries = (
        is_new_day
        & ind["is_week_start"].astype(bool)
        & weak_friday
        & vol_ok
    ).fillna(False)

    # --- gestion de salida: tiempo en mercado + stop por ATR -----------
    entry_day_id = day_id.where(entries).ffill()
    days_since_entry = day_id - entry_day_id
    time_exit = (is_new_day & (days_since_entry >= hold_days) & entry_day_id.notna()).fillna(False)

    entry_price = df["open"].where(entries).ffill()
    entry_atr = ind["atr20"].where(entries).ffill()
    stop_level = entry_price - atr_mult * entry_atr
    stop_exit = ((df["close"] < stop_level) & entry_price.notna()).fillna(False)

    exits = (time_exit | stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits