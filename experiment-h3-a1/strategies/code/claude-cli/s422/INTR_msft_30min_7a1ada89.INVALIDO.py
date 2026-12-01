import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "barras_antes_cierre": (1, 4, "int"),
    "umbral_primer_tramo": (0.0, 1.0, "float"),
    "holgura_maximo": (0.0, 1.0, "float"),
}

_ATR_PERIOD = 14  # ventana fija (en días) para el ATR% usado como escala, no es parámetro libre


def _daily_building_blocks(df):
    """Construye series auxiliares por sesión, sin usar información futura."""
    day_key = df.index.normalize()

    grp = df.groupby(day_key)

    day_open = grp["open"].transform("first")
    bar_idx = grp.cumcount()
    n_bars = grp["close"].transform("count")
    bars_remaining = (n_bars - 1 - bar_idx).astype(float)

    # primer tramo del día: cierre de la barra 0, disponible (cerrado) desde la barra 1 en adelante
    first_bar_close = grp["close"].transform("first")
    r_primer = first_bar_close / day_open - 1.0

    # valores "de la barra anterior" (cerrada), para no mirar la barra que todavía no cerró
    prev_close = grp["close"].shift(1)
    r_dia_parcial_prev = prev_close / day_open - 1.0

    prev_high = grp["high"].shift(1)
    max_so_far_prev = prev_high.groupby(day_key).cummax()

    return day_key, day_open, bars_remaining, r_primer, r_dia_parcial_prev, max_so_far_prev, prev_close


def _atr_pct_series(df, day_key):
    """ATR% diario conocido ANTES de que empiece el día (usa solo días previos)."""
    daily_high = df.groupby(day_key)["high"].max()
    daily_low = df.groupby(day_key)["low"].min()
    daily_close = df.groupby(day_key)["close"].last()

    prev_daily_close = daily_close.shift(1)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(_ATR_PERIOD, min_periods=1).mean()
    # se usa el ATR calculado con días estrictamente anteriores al día en curso
    atr_known = atr.shift(1)
    prev_close_for_pct = daily_close.shift(1)
    atr_pct_daily = (atr_known / prev_close_for_pct).replace([np.inf, -np.inf], np.nan)

    atr_pct_intraday = day_key.map(atr_pct_daily)
    return pd.Series(atr_pct_intraday.values, index=day_key.index)


def indicators(df, barras_antes_cierre, umbral_primer_tramo, holgura_maximo):
    (
        day_key,
        day_open,
        bars_remaining,
        r_primer,
        r_dia_parcial_prev,
        max_so_far_prev,
        prev_close,
    ) = _daily_building_blocks(df)

    atr_pct = _atr_pct_series(df, day_key)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["bars_remaining"] = bars_remaining
    out["r_primer"] = r_primer
    out["r_dia_parcial_prev"] = r_dia_parcial_prev
    out["max_so_far_prev"] = max_so_far_prev
    out["prev_close"] = prev_close
    out["atr_pct"] = atr_pct
    out["open_actual"] = df["open"]

    out["umbral_primer_tramo_abs"] = umbral_primer_tramo * atr_pct
    out["techo_entrada"] = max_so_far_prev - holgura_maximo * atr_pct
    out["bars_remaining_target"] = float(barras_antes_cierre)

    return out


def generate_signals(df, barras_antes_cierre, umbral_primer_tramo, holgura_maximo):
    ind = indicators(df, barras_antes_cierre, umbral_primer_tramo, holgura_maximo)

    entry_bar = ind["bars_remaining"] == float(barras_antes_cierre)

    cond_primer_tramo = ind["r_primer"] > ind["umbral_primer_tramo_abs"]
    cond_dia_positivo = ind["r_dia_parcial_prev"] > 0.0
    # "precio actual" = apertura de la barra de entrada (precio al que se ejecutaría)
    cond_no_extremo = ind["open_actual"] < ind["techo_entrada"]

    entries = entry_bar & cond_primer_tramo & cond_dia_positivo & cond_no_extremo
    entries = entries.fillna(False)

    es_ultima_barra = ind["bars_remaining"] == 0.0
    rompe_apertura = df["close"] < ind["day_open"]

    exits = (es_ultima_barra | rompe_apertura).fillna(False)

    return entries.astype(bool), exits.astype(bool)