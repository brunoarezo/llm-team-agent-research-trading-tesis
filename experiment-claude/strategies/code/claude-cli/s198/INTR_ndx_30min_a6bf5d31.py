import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: "Prima de la hora de la semana en NDX 30min"
# Compra sistemática en la ventana de cierre de los días de vencimiento
# semanal de opciones (lunes, miércoles, viernes), condicionada a que el
# índice esté arriba en la sesión (gamma corto de los market makers) y a
# que haya confirmación de volumen en la barra previa.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "bars_before_close": (1, 6, "int"),     # nº de barras de 30min antes del cierre en que se entra
    "vol_n": (5, 30, "int"),                # ventana para la media de volumen
    "vol_mult": (0.5, 2.0, "float"),        # múltiplo de la media de volumen exigido
    "min_ret_pct": (-0.20, 0.50, "float"),  # retorno mínimo de sesión (en %) para considerar gamma corto
}

# Sesión de contado americana asumida: 09:30 - 16:00 hora de Nueva York,
# con barras de 30min que arrancan en :00 y :30 (13 barras/día).
_SESSION_CLOSE_MINUTES = 16 * 60          # 16:00 -> minuto 960
_LAST_BAR_START_MINUTES = _SESSION_CLOSE_MINUTES - 30  # 15:30 -> última barra del día


def _session_day_key(df):
    # Clave de día (sin hora) para agrupar operaciones intradía sin mezclar sesiones.
    return df.index.floor("D")


def indicators(df, bars_before_close, vol_n, vol_mult, min_ret_pct):
    day_key = _session_day_key(df)

    # Apertura de la sesión del día (el primer valor disponible cronológicamente
    # ese mismo día; nunca usa barras futuras, solo la primera barra ya vista).
    session_open = df.groupby(day_key)["open"].transform("first")

    # Retorno acumulado de la sesión hasta la barra actual (ya cerrada).
    cum_return_pct = (df["close"] / session_open - 1.0) * 100.0

    # Volumen de la barra previa cerrada y su media móvil (causal: solo pasado).
    prev_volume = df["volume"].shift(1)
    vol_ma_prev = df["volume"].rolling(vol_n, min_periods=vol_n).mean().shift(1)
    vol_ratio = prev_volume / vol_ma_prev.replace(0.0, np.nan)

    # Minutos que faltan para el cierre de sesión (960 = 16:00), en base al reloj,
    # nunca a un ranking calculado sobre barras futuras del día.
    minute_of_day = df.index.hour * 60 + df.index.minute
    minutes_to_close = _SESSION_CLOSE_MINUTES - minute_of_day

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["cum_return_pct"] = cum_return_pct
    out["prev_volume"] = prev_volume
    out["vol_ma_prev"] = vol_ma_prev
    out["vol_ratio"] = vol_ratio
    out["vol_threshold"] = vol_mult
    out["minutes_to_close"] = minutes_to_close
    out["weekday"] = df.index.dayofweek
    out["min_ret_pct"] = min_ret_pct
    out["target_entry_minutes_to_close"] = bars_before_close * 30
    return out


def generate_signals(df, bars_before_close, vol_n, vol_mult, min_ret_pct):
    ind = indicators(df, bars_before_close, vol_n, vol_mult, min_ret_pct)
    day_key = _session_day_key(df)

    # --- Condiciones de entrada ---------------------------------------
    is_expiry_weekday = ind["weekday"].isin([0, 2, 4])  # lunes, miércoles, viernes

    target_minutes_to_close = bars_before_close * 30
    is_entry_bar = ind["minutes_to_close"] == target_minutes_to_close

    is_session_up = ind["cum_return_pct"] > min_ret_pct

    vol_ok = ind["prev_volume"] > (vol_mult * ind["vol_ma_prev"])

    entries = (
        is_expiry_weekday
        & is_entry_bar
        & is_session_up
        & vol_ok
    ).fillna(False)

    # --- Condiciones de salida ------------------------------------------
    # 1) Cierre en la última barra de 30min de la sesión de contado.
    is_last_bar_of_session = ind["minutes_to_close"] == 30  # barra que arranca a las 15:30

    # 2) Stop de estructura: la barra de entrada marca su mínimo; si alguna
    #    barra posterior del MISMO día perfora ese mínimo, se sale.
    entry_low_raw = df["low"].where(entries)
    entry_low_active = entry_low_raw.groupby(day_key).ffill()
    stop_hit = df["low"] < entry_low_active

    exits = (is_last_bar_of_session | stop_hit).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits