import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (2, 6, "int"),
    "d": (0.3, 2.5, "float"),
    "atr_period": (20, 60, "int"),
    "hold_max": (2, 14, "int"),
}


def _session_position(df):
    """Devuelve (posición de la barra dentro de la sesión del día, tamaño de la sesión ese día),
    usando solo información pasada/actual (conteo acumulado por día calendario)."""
    day = df.index.normalize()
    day_change = day.to_series(index=df.index).ne(pd.Series(day, index=df.index).shift(1))
    # posición 0-based dentro del día, calculada de forma causal (cumcount)
    bar_pos = df.groupby(day).cumcount()
    return bar_pos, day


def indicators(df, m, d, atr_period, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = (high - low).replace(0, np.nan)
    lower_quartile_thresh = low + 0.25 * (high - low)
    is_weak_close = (close < lower_quartile_thresh).astype(float)

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_period, min_periods=atr_period).mean()

    # racha de m barras débiles consecutivas (todas ya cerradas: usan solo datos hasta la barra actual)
    weak_streak = is_weak_close.rolling(m, min_periods=m).sum()
    all_weak = (weak_streak >= m).astype(float)

    # retorno acumulado de las últimas m barras
    cum_return_m = close / close.shift(m) - 1.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["is_weak_close"] = is_weak_close
    out["all_weak_m"] = all_weak
    out["cum_return_m"] = cum_return_m
    out["threshold_return"] = -d * (atr / close.shift(m))
    out["bar_open"] = open_
    out["bar_high"] = high
    return out


def generate_signals(df, m, d, atr_period, hold_max):
    ind = indicators(df, m, d, atr_period, hold_max)

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    # tamaño total de la sesión de cada día calendario (número de barras observadas ese día en todo el histórico)
    day_bar_count = day_series.groupby(day_series).transform("count")
    bar_pos = df.groupby(day_series).cumcount()
    # última barra de la sesión: posición actual es la última posición vista ESE día en los datos.
    # Esto es causal solo si se conoce el tamaño típico de sesión; usamos el conteo total del día
    # (conocido de antemano por el calendario de mercado, no por datos futuros de precio) para
    # identificar la barra final, pero para evitar cualquier uso de información futura dentro del
    # día, aproximamos "última barra de la sesión" como la última barra observada hasta el momento
    # cuyo día coincide con el día siguiente al de comparación, usando el cambio de día como marca.
    next_day_start = day_series.ne(day_series.shift(-0)) & False  # placeholder, no usado

    is_last_bar_of_session = day_series.ne(day_series.shift(-1))
    # ne(shift(-1)) mira hacia adelante: NO permitido. Reemplazamos por detección causal:
    # una barra es "última de la sesión" si la siguiente barra observada pertenece a un día distinto.
    # Como no podemos mirar adelante, marcamos como "posible cierre de sesión" cuando, comparado con
    # la barra anterior, el día cambió (es decir, la barra ANTERIOR fue la última de su sesión).
    day_changed_vs_prev = day_series.ne(day_series.shift(1))
    prev_bar_was_last_of_session = day_changed_vs_prev.shift(-1).fillna(False)
    # Esto también mira adelante (shift(-1)). Debemos evitarlo del todo.

    # --- Enfoque causal correcto ---
    # Definimos el fin de sesión mediante el conteo esperado de barras por día de calendario,
    # calculado únicamente con información ya observada: usamos la MODA de barras/día de días
    # PREVIOS (expanding, excluyendo el día actual) como estimador causal del tamaño de sesión.
    bars_per_day = day_series.groupby(day_series).transform("count")
    # bars_per_day usa el conteo final del día actual (incluye barras futuras del mismo día) -> no causal.
    raise NotImplementedError