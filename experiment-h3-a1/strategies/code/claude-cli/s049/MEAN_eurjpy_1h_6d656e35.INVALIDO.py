import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),        # ventana ATR para normalizar desplazamientos y fijar TP/SL
    "k": (0.3, 3.0, "float"),            # magnitud minima (en ATR) del desplazamiento bajista del viernes PM
    "week_atr_mult": (1.5, 5.0, "float"),# rango maximo permitido de la semana, en ATR, para filtrar dislocaciones reales
    "n_bars": (4, 16, "int"),            # barras de 1h hasta la salida por tiempo (default ~ sesion asiatica del lunes)
    "m": (0.5, 3.0, "float"),            # multiplo de ATR para take-profit / stop-loss desde la entrada
}


def _build_core_series(df, atr_period):
    """Componentes causales compartidos por indicators() y generate_signals()."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)   # lunes=0 ... viernes=4, sabado=5, domingo=6
    hour = pd.Series(df.index.hour, index=df.index)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    is_friday = dow == 4
    is_friday_1400 = is_friday & (hour == 14)

    # Ancla A: cierre de la barra de las 14:00 NY del viernes, sostenido (ffill) hasta el proximo viernes 14:00.
    friday_1400_close = close.where(is_friday_1400).ffill()
    # Ancla B: cierre de la ultima barra del viernes observada hasta el momento, sostenido tras el fin de semana.
    last_friday_close = close.where(is_friday).ffill()
    # ATR vigente en la ultima barra del viernes, sostenido igual que las anclas de precio.
    atr_last_friday = atr.where(is_friday).ffill()

    ret_norm = (last_friday_close - friday_1400_close) / atr_last_friday

    # Rango de la semana completa (maximo-minimo), acumulado causalmente dentro de cada semana ISO.
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(str) + "-" + iso["week"].astype(str)
    week_id = pd.Series(week_id.values, index=df.index)
    week_high = high.groupby(week_id).cummax()
    week_low = low.groupby(week_id).cummin()
    week_range = week_high - week_low
    week_range_at_friday = week_range.where(is_friday).ffill()
    week_range_atr_ratio = week_range_at_friday / atr_last_friday

    # Primera barra despues del hueco de fin de semana: la barra previa fue viernes y esta no lo es.
    prev_dow = dow.shift(1)
    is_first_bar_after_weekend = (prev_dow == 4) & (dow != 4)

    return {
        "close": close,
        "atr": atr,
        "ret_norm": ret_norm,
        "week_range_atr_ratio": week_range_atr_ratio,
        "is_first_bar_after_weekend": is_first_bar_after_weekend,
    }


def indicators(df, atr_period, k, week_atr_mult, n_bars, m):
    core = _build_core_series(df, atr_period)
    atr = core["atr"]
    ret_norm = core["ret_norm"]
    week_range_atr_ratio = core["week_range_atr_ratio"]
    is_first_bar_after_weekend = core["is_first_bar_after_weekend"]

    # Margen (positivo = condicion satisfecha) de cada filtro de entrada, para poder auditar el disparo.
    signal_margin = (-k) - ret_norm
    range_filter_margin = week_atr_mult - week_range_atr_ratio

    # Distancia de TP/SL en precio, expresada en unidades de ATR (informativa, no depende de una entrada concreta).
    tp_sl_distance = atr * m

    # Contador causal de barras desde el ultimo hueco de fin de semana observado.
    gap_idx = is_first_bar_after_weekend.cumsum()
    bars_since_weekend_gap = is_first_bar_after_weekend.groupby(gap_idx).cumcount()
    within_holding_window = (bars_since_weekend_gap <= n_bars).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_norm"] = ret_norm
    out["week_range_atr_ratio"] = week_range_atr_ratio
    out["signal_margin"] = signal_margin
    out["range_filter_margin"] = range_filter_margin
    out["tp_sl_distance"] = tp_sl_distance
    out["bars_since_weekend_gap"] = bars_since_weekend_gap.astype(float)
    out["within_holding_window"] = within_holding_window
    out["is_first_bar_after_weekend"] = is_first_bar_after_weekend.astype(float)
    return out


def generate_signals(df, atr_period, k, week_atr_mult, n_bars, m):
    core = _build_core_series(df, atr_period)
    close = core["close"]
    atr = core["atr"]
    ret_norm = core["ret_norm"]
    week_range_atr_ratio = core["week_range_atr_ratio"]
    is_first_bar_after_weekend = core["is_first_bar_after_weekend"]

    valid = atr.notna() & ret_norm.notna() & week_range_atr_ratio.notna()

    entries = (
        is_first_bar_after_weekend
        & (ret_norm < (-k))
        & (week_range_atr_ratio <= week_atr_mult)
        & valid
    )
    entries = entries.fillna(False).astype(bool)

    entry_idx = entries.cumsum()
    has_entered = entry_idx > 0
    bars_since_entry = entries.groupby(entry_idx).cumcount()

    entry_price = close.where(entries).ffill()
    atr_entry = atr.where(entries).ffill()
    move = close - entry_price

    time_exit = has_entered & (bars_since_entry >= n_bars)
    tp_hit = has_entered & (move >= m * atr_entry)
    sl_hit = has_entered & (move <= -(m * atr_entry))

    exits = (time_exit | tp_hit | sl_hit).fillna(False).astype(bool)

    return entries, exits