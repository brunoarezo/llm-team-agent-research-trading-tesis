import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hueco_atr": (0.1, 2.0, "float"),
    "rec_min": (0.2, 0.9, "float"),
    "hold_bars": (1, 8, "int"),
    "vol_min_bps": (20.0, 250.0, "float"),
}


def _day_id(df):
    # Identificador de día de sesión, creciente, basado únicamente en la
    # fecha de cada barra (información ya disponible en la propia barra).
    dates = pd.Series(df.index.date, index=df.index)
    is_first_bar = dates.ne(dates.shift(1))
    is_first_bar.iloc[0] = True
    day_id = is_first_bar.cumsum()
    return day_id, is_first_bar


def indicators(df, hueco_atr, rec_min, hold_bars, vol_min_bps):
    eps = 1e-12
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    day_id, is_first_bar = _day_id(df)

    # ATR(14) causal, calculado sobre barras de 1h hasta la barra actual
    # (inclusive), sin usar ninguna barra futura.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_d = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    # Cierre del día hábil anterior: se calcula el cierre final de cada día
    # UNA VEZ ese día ya terminó (día completo), y se desplaza un día hacia
    # adelante en la serie de días (shift(1) a nivel de día, nunca dentro del
    # mismo día), de modo que a cada barra de un día nuevo solo le llega
    # información de un día ya cerrado en el pasado.
    daily_last_close = close.groupby(day_id).last()
    prev_day_close_by_day = daily_last_close.shift(1)
    close_prev_dia = day_id.map(prev_day_close_by_day)

    # Posición de la barra dentro del día (0 = primera barra). cumcount solo
    # usa barras ya vistas del mismo día, nunca barras futuras.
    bars_since_day_start = df.groupby(day_id).cumcount()

    # Open de la primera barra del día, "congelado" en ese valor para todas
    # las barras del día (el open de la primera barra ya quedó fijado y es
    # pasado para el resto de las barras de ese día).
    first_open_by_day = open_.groupby(day_id).first()
    first_open = day_id.map(first_open_by_day)
    first_close_by_day = close.where(is_first_bar).groupby(day_id).first()
    first_close = day_id.map(first_close_by_day)
    first_low_by_day = low.where(is_first_bar).groupby(day_id).first()
    first_low = day_id.map(first_low_by_day)
    first_high_by_day = high.where(is_first_bar).groupby(day_id).first()
    first_high = day_id.map(first_high_by_day)
    first_atr_by_day = atr_d.where(is_first_bar).groupby(day_id).first()
    first_atr = day_id.map(first_atr_by_day)

    gap_atr = (close_prev_dia - first_open) / (first_atr + eps)
    recovery = (first_close - first_low) / (first_high - first_low + eps)
    vol_bps = (first_atr / (first_close.replace(0, np.nan))) * 10000.0
    vol_bps = vol_bps.fillna(0.0)

    # Longitud típica de un día de sesión, estimada SOLO con días ya
    # completados en el pasado (shift(1) a nivel de día + mediana expansiva),
    # para poder forzar una salida de seguridad antes del cierre sin usar
    # ninguna barra futura del día en curso.
    day_sizes = df.groupby(day_id).size()
    hist_typical_len = day_sizes.shift(1).expanding(min_periods=1).median()
    hist_typical_len = hist_typical_len.reindex(day_id.values)
    hist_typical_len.index = df.index
    hist_typical_len = hist_typical_len.fillna(hist_typical_len.max())
    hist_typical_len = hist_typical_len.fillna(1e9)

    out = pd.DataFrame(index=df.index)
    out["atr_d"] = atr_d
    out["close_prev_dia"] = close_prev_dia
    out["is_first_bar"] = is_first_bar.astype(float)
    out["bars_since_day_start"] = bars_since_day_start.astype(float)
    out["gap_atr"] = gap_atr
    out["recovery"] = recovery
    out["vol_bps"] = vol_bps
    out["hist_typical_len"] = hist_typical_len
    out["day_id"] = day_id.astype(float)
    return out


def generate_signals(df, hueco_atr, rec_min, hold_bars, vol_min_bps):
    eps = 1e-12
    ind = indicators(df, hueco_atr, rec_min, hold_bars, vol_min_bps)
    close = df["close"]

    is_first_bar = ind["is_first_bar"] > 0.5
    gap_atr = ind["gap_atr"]
    recovery = ind["recovery"]
    vol_bps = ind["vol_bps"]
    close_prev_dia = ind["close_prev_dia"]
    bars_since_day_start = ind["bars_since_day_start"]
    hist_typical_len = ind["hist_typical_len"]

    cond_gap = gap_atr >= hueco_atr
    cond_no_breakout = gap_atr <= hueco_atr * 4.0
    cond_absorcion = recovery >= rec_min
    cond_coste = vol_bps >= vol_min_bps
    cond_prev_valid = close_prev_dia.notna()

    entries = (
        is_first_bar
        & cond_prev_valid
        & cond_gap
        & cond_no_breakout
        & cond_absorcion
        & cond_coste
    )
    entries = entries.fillna(False)

    # Salida por tiempo: hold_bars barras después de la barra de entrada.
    # shift(hold_bars) mira hacia el pasado (una entrada ocurrida hace
    # hold_bars barras), nunca hacia adelante.
    exit_by_hold = entries.shift(hold_bars).fillna(False)

    # Salida anticipada: el hueco quedó cerrado (prima cobrada), usando solo
    # el precio de cierre actual y el cierre del día anterior (ya conocido).
    exit_gap_closed = (close >= close_prev_dia).fillna(False)

    # Salida de seguridad: nunca mantener la posición cerca del cierre de la
    # sesión. El largo típico del día se estima únicamente con días pasados
    # ya completados (ver indicators), por lo que esta salida tampoco usa
    # información futura de la barra o del día en curso.
    exit_session_safety = (bars_since_day_start >= (hist_typical_len - 1)).fillna(False)

    exits = exit_by_hold | exit_gap_closed | exit_session_safety
    exits = exits.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)
    return entries, exits