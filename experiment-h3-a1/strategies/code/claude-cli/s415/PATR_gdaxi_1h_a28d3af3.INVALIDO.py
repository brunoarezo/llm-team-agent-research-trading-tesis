import pandas as pd
import numpy as np
import math

# Parámetro de tendencia de medio plazo fijado como constante interna (no es un
# grado de libertad libre: el contrato permite como máximo 5 parámetros y los
# 5 que sí se declaran son los que realmente mueven la economía de la idea:
# tamaño de la ventana de apertura, umbral de desequilibrio, ventana de ATR,
# tiempo máximo en mercado y stop). 20 sesiones es el estándar de "mes de
# trading" usado habitualmente para un filtro de tendencia diaria.
VENT_TEND = 20

PARAM_SPACE = {
    "n_barras_apertura": (2, 5, "int"),
    "umbral_atr": (0.2, 1.5, "float"),
    "vent_atr": (10, 80, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_building_blocks(df):
    """Agrupa las barras horarias por sesión (día) y devuelve, alineadas
    barra-a-barra, las cantidades necesarias sin usar información futura."""
    dates = pd.Series(df.index.date, index=df.index)
    grouped = df.groupby(dates)

    daily_open = grouped["open"].first()
    daily_high = grouped["high"].max()
    daily_low = grouped["low"].min()
    daily_close = grouped["close"].last()

    bar_pos = grouped.cumcount()
    session_size = grouped["close"].transform("size")
    is_last_bar = (bar_pos == (session_size - 1))

    session_open_bar = dates.map(daily_open)

    return dates, daily_open, daily_high, daily_low, daily_close, bar_pos, is_last_bar, session_open_bar


def indicators(df, n_barras_apertura, umbral_atr, vent_atr, hold_bars, stop_atr):
    (dates, daily_open, daily_high, daily_low, daily_close,
     bar_pos, is_last_bar, session_open_bar) = _session_building_blocks(df)

    # ATR diario normalizado: media del rango (high-low)/close de las
    # vent_atr sesiones COMPLETAS anteriores (shift(1) excluye la sesión
    # en curso, que todavía no cerró).
    daily_range_norm = (daily_high - daily_low) / daily_close
    atr_diario = daily_range_norm.rolling(vent_atr, min_periods=vent_atr).mean().shift(1)

    # Filtro de tendencia: cierre de la última sesión completa vs su media
    # móvil de VENT_TEND sesiones, ambos calculados solo con sesiones ya
    # cerradas antes del día en curso.
    trend_ma = daily_close.rolling(VENT_TEND, min_periods=VENT_TEND).mean()
    trend_close_prev = daily_close.shift(1)
    trend_ma_prev = trend_ma.shift(1)

    atr_bar = dates.map(atr_diario)
    trend_close_prev_bar = dates.map(trend_close_prev)
    trend_ma_prev_bar = dates.map(trend_ma_prev)

    # Desplazamiento de apertura: retorno del cierre actual respecto al open
    # de la primera barra de SU PROPIA sesión (información ya disponible en
    # el momento de cerrar la barra actual, nada futuro).
    r_apertura = (df["close"] / session_open_bar) - 1.0

    out = pd.DataFrame(index=df.index)
    out["r_apertura"] = r_apertura
    out["atr_diario_norm"] = atr_bar
    out["trend_close_prev"] = trend_close_prev_bar
    out["trend_ma_prev"] = trend_ma_prev_bar
    out["bar_pos_sesion"] = bar_pos.astype(float)
    out["umbral_atr_nivel"] = -umbral_atr * atr_bar
    out["es_barra_senal"] = (bar_pos == (n_barras_apertura - 1)).astype(float)
    out["es_ultima_barra"] = is_last_bar.astype(float)
    out["stop_nivel_frac"] = stop_atr * atr_bar

    return out


def generate_signals(df, n_barras_apertura, umbral_atr, vent_atr, hold_bars, stop_atr):
    ind = indicators(df, n_barras_apertura, umbral_atr, vent_atr, hold_bars, stop_atr)

    r_apertura = ind["r_apertura"].to_numpy()
    atr_bar = ind["atr_diario_norm"].to_numpy()
    trend_close_prev = ind["trend_close_prev"].to_numpy()
    trend_ma_prev = ind["trend_ma_prev"].to_numpy()
    bar_pos = ind["bar_pos_sesion"].to_numpy()
    is_last_bar = ind["es_ultima_barra"].to_numpy().astype(bool)
    closes = df["close"].to_numpy()

    n = len(df)
    senal_barra = (bar_pos == (n_barras_apertura - 1))

    with np.errstate(invalid="ignore"):
        cond_shock = r_apertura < (-umbral_atr * atr_bar)
        cond_tendencia = trend_close_prev > trend_ma_prev

    raw_entry = senal_barra & cond_shock & cond_tendencia & (~is_last_bar)
    raw_entry = np.where(np.isnan(atr_bar) | np.isnan(trend_ma_prev), False, raw_entry)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    pos_open = False
    entry_i = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if pos_open:
            bars_held = i - entry_i
            stop_level = entry_price * (1.0 - stop_atr * entry_atr)
            cond_time = bars_held >= hold_bars
            cond_last = is_last_bar[i]
            cond_stop = closes[i] <= stop_level

            if cond_time or cond_last or cond_stop:
                exits[i] = True
                pos_open = False
                entry_i = -1
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if raw_entry[i]:
                entries[i] = True
                pos_open = True
                entry_i = i
                entry_price = closes[i]
                entry_atr = atr_bar[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s