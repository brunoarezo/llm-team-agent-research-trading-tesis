import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_win": (5, 60, "int"),
    "vol_pct": (50, 95, "int"),
    "trend_ma": (20, 250, "int"),
    "hold_bars": (1, 5, "int"),
}

# Ventana (en días) usada para estimar, de forma puramente causal, cuántas
# barras suele tener una sesión de negociación (para detectar la última
# barra disponible del día SIN mirar barras futuras).
_SESSION_LEN_LOOKBACK_DAYS = 20


def _session_structure(df):
    """Devuelve día-id, posición de la barra dentro del día y un flag causal
    de "última barra del día", todo calculado sin usar información futura.

    La clave: para saber cuántas barras tiene "hoy" normalmente, solo se usa
    la duración (ya conocida y cerrada) de los días ANTERIORES, nunca el
    propio día en curso ni días posteriores.
    """
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)  # solo mira hacia atrás
    is_new_day = dates != prev_dates
    if len(is_new_day) > 0:
        is_new_day.iloc[0] = True

    day_id = is_new_day.cumsum()

    # Posición de la barra dentro del día: cumcount es secuencial, solo usa
    # filas ya vistas (pasadas o la actual), nunca filas futuras.
    bar_in_day = df.groupby(day_id).cumcount() + 1

    # Duración total (en barras) de cada día. Solo se usará para días que ya
    # terminaron, nunca para el día en curso.
    day_totals = bar_in_day.groupby(day_id).transform("max")
    day_totals_by_day = day_totals.groupby(day_id).first()

    # Duración esperada de "hoy" = mediana de la duración de los últimos
    # _SESSION_LEN_LOOKBACK_DAYS días ANTERIORES (shift(1) a nivel de día,
    # es decir, excluye el día actual por completo).
    expected_len_by_day = (
        day_totals_by_day.shift(1)
        .rolling(_SESSION_LEN_LOOKBACK_DAYS, min_periods=1)
        .median()
    )
    expected_len = day_id.map(expected_len_by_day)
    expected_len_rounded = expected_len.round()

    is_last_bar_of_day = (bar_in_day.astype(float) == expected_len_rounded) & expected_len_rounded.notna()

    return day_id, bar_in_day, is_last_bar_of_day.fillna(False)


def indicators(df, vol_win, vol_pct, trend_ma, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_win).std()
    # Umbral de volatilidad: percentil causal (ventana móvil trailing, NO
    # centrada) de las últimas 500 barras de volatilidad.
    vol_threshold = realized_vol.rolling(500, min_periods=50).quantile(vol_pct / 100.0)

    trend_ma_val = close.rolling(trend_ma).mean()

    day_id, bar_in_day, is_last_bar_of_day = _session_structure(df)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["trend_ma_val"] = trend_ma_val
    out["day_id"] = day_id.astype(float)
    out["bar_in_day"] = bar_in_day.astype(float)
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    return out


def generate_signals(df, vol_win, vol_pct, trend_ma, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_win).std()
    vol_threshold = realized_vol.rolling(500, min_periods=50).quantile(vol_pct / 100.0)
    trend_ma_val = close.rolling(trend_ma).mean()

    day_id, bar_in_day, is_last_bar_of_day = _session_structure(df)

    low_vol = realized_vol < vol_threshold
    uptrend = close > trend_ma_val

    entries = (is_last_bar_of_day & low_vol & uptrend).fillna(False)

    # Día en el que hubo una entrada (agregado causal: para un día ya
    # cerrado esta información es un hecho histórico conocido).
    entry_by_day = entries.groupby(day_id).any()
    # Se consulta desplazado un día hacia atrás: al llegar a las barras de
    # "hoy", solo usamos si el día ANTERIOR tuvo entrada, nunca el propio día
    # en curso ni días futuros.
    prev_day_had_entry = entry_by_day.shift(1)
    prev_day_had_entry_mapped = day_id.map(prev_day_had_entry).fillna(False).astype(bool)

    exits = (bar_in_day == hold_bars) & prev_day_had_entry_mapped

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits