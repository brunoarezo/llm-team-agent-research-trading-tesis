import numpy as np
import pandas as pd

# Horas FIJAS de la idea: cierre de contado europeo (Xetra ~17:30 CET) y
# reapertura del contado europeo al día siguiente (~09:00 CET). Con velas de
# 2h, la barra que va de 16:00 a 18:00 es la que "cierra" la sesión europea,
# y la barra que va de 08:00 a 10:00 es la que "reabre" la sesión europea.
# No son parámetros: son fijas, tal como exige la idea.
CLOSE_HOUR = 16
OPEN_HOUR = 8

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # nº de sesiones previas para el ATR de sesión
    "umbral_rango": (0.3, 3.0, "float"),   # rango de sesión / ATR de sesiones previas
    "decil_min": (0.0, 0.3, "float"),      # posición mínima del cierre dentro del rango diario
    "stop_atr": (0.5, 4.0, "float"),       # stop opcional, en múltiplos de ATR de sesión
}


def _session_building_blocks(df, atr_n):
    """Bloques comunes a indicators() y generate_signals(): rango de la
    sesión europea (acumulado intradía, sin fuga hacia el futuro) y un ATR
    de sesión calculado únicamente con sesiones PREVIAS ya cerradas."""

    idx = df.index
    hours = idx.hour

    session_mask = pd.Series((hours >= OPEN_HOUR) & (hours <= CLOSE_HOUR), index=idx)
    close_mask = pd.Series(hours == CLOSE_HOUR, index=idx)
    open_mask = pd.Series(hours == OPEN_HOUR, index=idx)

    date_key = idx.normalize()

    high_masked = df["high"].where(session_mask)
    low_masked = df["low"].where(session_mask)

    # Acumulado dentro del día: en cada barra usa solo lo visto hasta esa
    # barra de ese mismo día de sesión (causal, sin mirar hacia adelante).
    session_high = high_masked.groupby(date_key).cummax()
    session_low = low_masked.groupby(date_key).cummin()
    session_range = session_high - session_low

    close_index = idx[close_mask.values]
    sh_close = session_high.loc[close_index]
    sl_close = session_low.loc[close_index]
    rng_close = sh_close - sl_close
    c_close = df["close"].loc[close_index]
    prev_c_close = c_close.shift(1)  # cierre de la sesión europea ANTERIOR

    tr_close = pd.concat(
        [rng_close, (sh_close - prev_c_close).abs(), (sl_close - prev_c_close).abs()],
        axis=1,
    ).max(axis=1)

    # ATR de sesión: media de las TR de las atr_n sesiones previas, excluyendo
    # explícitamente la sesión actual (shift(1)) para no usar su propio rango.
    atr_close = tr_close.shift(1).rolling(atr_n, min_periods=atr_n).mean()

    atr_full = atr_close.reindex(idx)
    range_close_full = rng_close.reindex(idx)

    close_position = (df["close"] - session_low) / session_range.replace(0, np.nan)

    range_norm = range_close_full / atr_full

    return {
        "session_mask": session_mask,
        "close_mask": close_mask,
        "open_mask": open_mask,
        "session_high": session_high,
        "session_low": session_low,
        "session_range": session_range,
        "atr_full": atr_full,
        "range_norm": range_norm,
        "close_position": close_position,
    }


def indicators(df, atr_n, umbral_rango, decil_min, stop_atr):
    blocks = _session_building_blocks(df, atr_n)

    session_range_ffill = blocks["session_range"].ffill()
    atr_ffill = blocks["atr_full"].ffill()
    range_norm_ffill = blocks["range_norm"].ffill()
    close_position_ffill = blocks["close_position"].ffill()

    stop_level = blocks["session_low"] - stop_atr * atr_ffill

    out = pd.DataFrame(index=df.index)
    out["session_high"] = blocks["session_high"].ffill()
    out["session_low"] = blocks["session_low"].ffill()
    out["session_range"] = session_range_ffill
    out["atr_sesion"] = atr_ffill
    out["rango_normalizado"] = range_norm_ffill
    out["posicion_cierre"] = close_position_ffill
    out["stop_level"] = stop_level
    out["umbral_rango_ref"] = umbral_rango
    out["decil_min_ref"] = decil_min

    return out


def generate_signals(df, atr_n, umbral_rango, decil_min, stop_atr):
    blocks = _session_building_blocks(df, atr_n)

    close_mask = blocks["close_mask"]
    open_mask = blocks["open_mask"]
    range_norm = blocks["range_norm"]
    close_position = blocks["close_position"]
    session_low = blocks["session_low"]
    session_range = blocks["session_range"]
    atr_full = blocks["atr_full"]

    valid = range_norm.notna() & (session_range > 0)

    entries = (
        close_mask
        & valid
        & (range_norm < umbral_rango)
        & (close_position > decil_min)
    )
    entries = entries.fillna(False)

    # Nivel de stop fijado en la propia barra de entrada, propagado hacia
    # adelante (causal) hasta la siguiente entrada.
    stop_raw = (session_low - stop_atr * atr_full).where(entries)
    stop_level_ffill = stop_raw.ffill()
    stop_hit = (df["low"] < stop_level_ffill) & stop_level_ffill.notna() & (~entries)

    exits = (open_mask | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits