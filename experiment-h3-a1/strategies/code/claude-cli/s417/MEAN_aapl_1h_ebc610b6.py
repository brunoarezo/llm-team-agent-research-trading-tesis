import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_min": (0.1, 2.0, "float"),
    "abs_frac": (0.1, 0.8, "float"),
    "tendencia_barras": (30, 300, "int"),
    "sl_mult": (0.2, 3.0, "float"),
}


def _session_building_blocks(df):
    """Bloques causales comunes a indicators() y generate_signals().

    Todo se calcula con información disponible en o antes de la barra actual:
    - is_new_session compara la fecha de la barra actual con la de la barra
      ANTERIOR (shift(1), es decir, pasado).
    - target_level / stop_level se fijan en la primera barra de cada sesión
      y se propagan hacia adelante con ffill (que solo copia valores ya
      conocidos del pasado, nunca del futuro).
    - atr_rel se calcula con el rango de las primeras-barras-de-sesión
      PREVIAS (se desplaza una posición antes de usarse), nunca con el de
      la sesión en curso.
    """
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session_date = pd.Series(df.index.date, index=df.index)
    prev_session_date = session_date.shift(1)
    is_new_session = (session_date != prev_session_date) | prev_session_date.isna()

    prev_close = close.shift(1)
    gap = open_ / prev_close - 1.0

    rng = (high - low)
    safe_rng = rng.where(rng > 0)
    abs_frac_val = ((close - low) / safe_rng).fillna(0.0)

    # Nivel objetivo de salida (close de la sesión previa) y nivel de stop,
    # ambos fijados solo en la primera barra de cada sesión y mantenidos
    # constantes el resto de la sesión vía ffill (solo pasado -> presente).
    raw_target = pd.Series(np.where(is_new_session, prev_close, np.nan), index=df.index)
    target_level = raw_target.ffill()

    raw_stop_ref = pd.Series(
        np.where(is_new_session, low - rng, np.nan), index=df.index
    )  # placeholder, se re-escala por sl_mult en generate_signals
    first_bar_low = pd.Series(np.where(is_new_session, low, np.nan), index=df.index).ffill()
    first_bar_rng = pd.Series(np.where(is_new_session, rng, np.nan), index=df.index).ffill()

    # ATR-proxy: media del rango de las primeras barras de sesión, usando
    # únicamente sesiones ANTERIORES a la actual (shift(1) sobre la serie
    # compactada de primeras barras, antes de reindexar/ffillear).
    first_bar_range_sparse = pd.Series(np.where(is_new_session, rng, np.nan), index=df.index)
    compact = first_bar_range_sparse.dropna()
    compact_roll = compact.rolling(14, min_periods=5).mean().shift(1)
    atr_abs = compact_roll.reindex(df.index).ffill()
    atr_rel = atr_abs / prev_close

    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "is_new_session": is_new_session,
        "gap": gap,
        "abs_frac_val": abs_frac_val,
        "target_level": target_level,
        "first_bar_low": first_bar_low,
        "first_bar_rng": first_bar_rng,
        "atr_rel": atr_rel,
    }


def indicators(df, gap_min, abs_frac, tendencia_barras, sl_mult):
    b = _session_building_blocks(df)
    close = b["close"]

    trend_ma = close.rolling(tendencia_barras, min_periods=max(10, tendencia_barras // 2)).mean()
    trend_ma_prev = trend_ma.shift(1)
    prev_close = close.shift(1)

    stop_level = b["first_bar_low"] - sl_mult * b["first_bar_rng"]
    gap_threshold = -gap_min * b["atr_rel"]

    out = pd.DataFrame(index=df.index)
    out["is_new_session"] = b["is_new_session"].astype(float)
    out["gap"] = b["gap"]
    out["gap_threshold"] = gap_threshold
    out["abs_frac_val"] = b["abs_frac_val"]
    out["atr_rel"] = b["atr_rel"]
    out["trend_ma_prev"] = trend_ma_prev
    out["prev_close"] = prev_close
    out["target_level"] = b["target_level"]
    out["stop_level"] = stop_level
    return out


def generate_signals(df, gap_min, abs_frac, tendencia_barras, sl_mult):
    b = _session_building_blocks(df)
    close = b["close"]

    is_new_session = b["is_new_session"]
    gap = b["gap"]
    abs_frac_val = b["abs_frac_val"]
    atr_rel = b["atr_rel"]
    target_level = b["target_level"]

    trend_ma = close.rolling(tendencia_barras, min_periods=max(10, tendencia_barras // 2)).mean()
    trend_ma_prev = trend_ma.shift(1)
    prev_close = close.shift(1)
    trend_ok = prev_close > trend_ma_prev

    gap_threshold = -gap_min * atr_rel

    entries = (
        is_new_session
        & (gap < gap_threshold)
        & (abs_frac_val > abs_frac)
        & trend_ok
    ).fillna(False)

    stop_level = b["first_bar_low"] - sl_mult * b["first_bar_rng"]

    exit_recovery = close >= target_level
    exit_stop = close < stop_level
    # Salida forzada: no se puede detectar causalmente la ÚLTIMA barra de la
    # sesión actual (eso exigiría mirar si la siguiente barra pertenece a
    # otra sesión, es decir, usar información futura). En su lugar, se cierra
    # a más tardar en la PRIMERA barra de la sesión siguiente, que se detecta
    # con datos ya conocidos en ese instante (comparación con la fecha de la
    # barra anterior). Si no hay posición abierta, esta señal es inocua.
    exit_forced_session_end = is_new_session

    exits = (exit_recovery | exit_stop | exit_forced_session_end).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits