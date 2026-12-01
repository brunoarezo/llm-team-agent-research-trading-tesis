import pandas as pd
import numpy as np
import math

# --------------------------------------------------------------------------
# Compresión de rango intradía y expansión en la apertura europea del DAX
#
# Hipótesis: durante la noche (sesión asiática/madrugada, con el libro real
# de Fráncfort cerrado) el GDAXI acumula desequilibrio de órdenes con muy
# poca liquidez real. Cuando abre la sesión europea, ese desequilibrio se
# descarga de golpe (cobertura de creadores de mercado + órdenes MOO
# institucionales). Esa ruptura solo es informativa cuando la noche previa
# fue "tranquila" (rango comprimido respecto al historial reciente): eso
# filtra las noches sin acumulación real, donde una ruptura sería ruido.
#
# Las horas de la sesión de Fráncfort (09:00-17:30, barras de 30min) son un
# hecho de calendario, no un parámetro libre: se fijan como constantes.
# --------------------------------------------------------------------------

SESSION_START_HOUR = 9.0   # primera barra de la sesión europea (09:00)
SESSION_END_HOUR = 17.0    # última barra de la sesión europea (17:00-17:30)


PARAM_SPACE = {
    "compression_mult": (0.3, 1.5, "float"),
    "lookback_days": (5, 40, "int"),
    "entry_bars": (1, 8, "int"),
    "stop_frac": (0.2, 0.8, "float"),
}


def _session_context(df):
    """
    Construye, de forma causal (solo con información hasta la barra actual),
    el rango nocturno acumulado y la posición dentro de la sesión europea.
    No depende de ningún parámetro optimizable: es pura estructura de
    calendario (hora del día), no información de mercado futura.
    """
    idx = df.index
    t_dec = idx.hour + idx.minute / 60.0
    is_session = pd.Series(
        (t_dec >= SESSION_START_HOUR) & (t_dec <= SESSION_END_HOUR),
        index=df.index,
    )

    # Arranque de un bloque "nocturno": la barra anterior era de sesión y la
    # actual ya no lo es. shift(1) solo mira hacia atrás (permitido).
    prev_is_session = is_session.shift(1).fillna(False)
    night_start = (~is_session) & prev_is_session
    group_id = night_start.cumsum().astype(int)
    # El grupo 0 es el resto inicial del dataset antes del primer bloque
    # nocturno detectado: no tiene una noche completa, se descarta.
    valid_group = group_id > 0

    # Máximo/mínimo nocturno acumulado de forma causal (cummax/cummin dentro
    # de cada bloque), luego propagado hacia adelante (ffill) para que las
    # barras de sesión mantengan el valor final ya cerrado de esa noche.
    raw_high = df["high"].where(~is_session)
    raw_low = df["low"].where(~is_session)

    running_high = raw_high.groupby(group_id).cummax()
    running_low = raw_low.groupby(group_id).cummin()

    overnight_high = running_high.groupby(group_id).ffill()
    overnight_low = running_low.groupby(group_id).ffill()
    overnight_range = overnight_high - overnight_low

    # Posición dentro de la sesión europea (1 = primera barra tras la
    # apertura, 2 = segunda, ...). Se reinicia en cada bloque.
    entry_bar_num = is_session.astype(int).groupby(group_id).cumsum()

    return {
        "t_dec": t_dec,
        "is_session": is_session,
        "group_id": group_id,
        "valid_group": valid_group,
        "overnight_high": overnight_high,
        "overnight_low": overnight_low,
        "overnight_range": overnight_range,
        "entry_bar_num": entry_bar_num,
    }


def _compression_flag(ctx, compression_mult, lookback_days):
    """
    Compara el rango nocturno de la sesión actual con la mediana de los
    rangos nocturnos de las 'lookback_days' sesiones ANTERIORES (excluyendo
    la actual). Todo el cálculo usa solo sesiones ya cerradas en el pasado.
    """
    group_id = ctx["group_id"]
    overnight_range = ctx["overnight_range"]

    max_group = int(group_id.max()) if len(group_id) else 0
    # Un valor de amplitud por sesión (constante dentro del grupo tras ffill).
    session_amp = overnight_range.groupby(group_id).last()
    session_amp = session_amp.reindex(range(0, max_group + 1))
    session_amp.loc[0] = np.nan  # grupo 0 es parcial/incompleto, se invalida

    rolling_median = session_amp.rolling(lookback_days, min_periods=lookback_days).median()
    prev_median = rolling_median.shift(1)  # excluye la sesión actual, solo pasado

    range_median_prev = group_id.map(prev_median)
    compression_ok = (overnight_range < compression_mult * range_median_prev) & range_median_prev.notna()

    return range_median_prev, compression_ok


def indicators(df, compression_mult, lookback_days, entry_bars, stop_frac):
    ctx = _session_context(df)
    range_median_prev, compression_ok = _compression_flag(ctx, compression_mult, lookback_days)

    stop_level = ctx["overnight_low"] + stop_frac * ctx["overnight_range"]

    out = pd.DataFrame(index=df.index)
    out["overnight_high"] = ctx["overnight_high"]
    out["overnight_low"] = ctx["overnight_low"]
    out["overnight_range"] = ctx["overnight_range"]
    out["range_median_prev"] = range_median_prev
    out["compression_ok"] = compression_ok.astype(float)
    out["entry_bar_num"] = ctx["entry_bar_num"].astype(float)
    out["stop_level"] = stop_level
    out["is_session"] = ctx["is_session"].astype(float)
    return out


def generate_signals(df, compression_mult, lookback_days, entry_bars, stop_frac):
    ctx = _session_context(df)
    range_median_prev, compression_ok = _compression_flag(ctx, compression_mult, lookback_days)

    is_session = ctx["is_session"]
    valid_group = ctx["valid_group"]
    overnight_high = ctx["overnight_high"]
    overnight_low = ctx["overnight_low"]
    overnight_range = ctx["overnight_range"]
    entry_bar_num = ctx["entry_bar_num"]
    group_id = ctx["group_id"]
    t_dec = ctx["t_dec"]

    close = df["close"]

    # Ruptura del máximo nocturno, solo dentro de la sesión y solo la
    # primera vez que ocurre en cada sesión (evita reentradas repetidas).
    breakout_raw = is_session & valid_group & (close > overnight_high)
    breakout_order = breakout_raw.astype(int).groupby(group_id).cumsum()
    first_breakout = breakout_raw & (breakout_order == 1)

    entries = (
        is_session
        & valid_group
        & compression_ok.fillna(False)
        & (entry_bar_num <= entry_bars)
        & first_breakout
    )

    stop_level = overnight_low + stop_frac * overnight_range
    exits = is_session & valid_group & (
        (close < stop_level) | (pd.Series(t_dec, index=df.index) >= SESSION_END_HOUR)
    )

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits