import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# PARAM_SPACE
# ---------------------------------------------------------------------------
PARAM_SPACE = {
    "barras_min": (2, 6, "int"),
    "tercio_alto": (0.5, 0.85, "float"),
    "descuento_bps": (5.0, 80.0, "float"),
}


def _session_id(df):
    """Identificador de sesión (día) para cada barra, basado solo en la fecha
    de la propia barra (no usa información futura)."""
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        return idx.normalize()
    return pd.to_datetime(idx).normalize()


def indicators(df, barras_min, tercio_alto, descuento_bps):
    """Valores continuos/intermedios usados por la estrategia.
    Todo se calcula con información disponible hasta la barra actual
    (o estrictamente anterior, cuando corresponde)."""
    barras_min = int(barras_min)
    session = _session_id(df)

    # Posición de la barra dentro de la sesión (0 = apertura del día).
    bar_number = df.groupby(session).cumcount()

    # Apertura del día: se conoce desde la primera barra de la sesión en adelante.
    day_open = df.groupby(session)["open"].transform("first")

    # Mínimo de las barras YA CERRADAS del día (no incluye la barra actual).
    low_shifted = df["low"].shift(1)
    low_shifted_in_session = low_shifted.where(bar_number != 0)
    min_hasta_ahora = low_shifted_in_session.groupby(session).cummin()

    # Datos de la última barra cerrada (i-1) y la anterior a esa (i-2),
    # válidos cuando bar_number >= 2 (garantizado por barras_min >= 2).
    low_prev = df["low"].shift(1)
    low_prev2 = df["low"].shift(2)
    high_prev = df["high"].shift(1)
    close_prev = df["close"].shift(1)
    volume_prev = df["volume"].shift(1)

    rango_prev = (high_prev - low_prev).replace(0, np.nan)
    close_frac_prev = (close_prev - low_prev) / rango_prev

    # Mediana de volumen de las últimas `barras_min` barras cerradas de la
    # MISMA sesión (rolling agrupado por sesión, luego desplazado una barra).
    vol_roll = (
        df.groupby(session)["volume"]
        .rolling(window=barras_min, min_periods=barras_min)
        .median()
    )
    vol_roll = vol_roll.reset_index(level=0, drop=True)
    vol_median_prev = vol_roll.shift(1)

    # Descuento actual respecto de la apertura del día, en bps (usa el precio
    # de apertura de la barra actual, dato disponible al momento de decidir).
    descuento_actual_bps = (day_open - df["open"]) / day_open * 10000.0

    # Tamaño típico de la sesión, estimado causalmente con el día ANTERIOR
    # (nunca con el día en curso), para aproximar el cierre de sesión sin
    # mirar al futuro.
    day_sizes = df.groupby(session).size()
    day_sizes_prev = day_sizes.shift(1)
    bars_esperadas_hoy = session.map(day_sizes_prev)

    out = pd.DataFrame(index=df.index)
    out["bar_number"] = bar_number
    out["day_open"] = day_open
    out["min_hasta_ahora"] = min_hasta_ahora
    out["low_prev"] = low_prev
    out["low_prev2"] = low_prev2
    out["close_frac_prev"] = close_frac_prev
    out["volume_prev"] = volume_prev
    out["vol_median_prev"] = vol_median_prev
    out["descuento_actual_bps"] = descuento_actual_bps
    out["bars_esperadas_hoy"] = bars_esperadas_hoy
    return out


def generate_signals(df, barras_min, tercio_alto, descuento_bps):
    barras_min = int(barras_min)
    ind = indicators(df, barras_min, tercio_alto, descuento_bps)

    bar_number = ind["bar_number"]

    # (a) al menos `barras_min` barras cerradas en la sesión.
    cond_a = bar_number >= barras_min

    # (b) higher-low estructural + cierre en el tercio alto del rango de la
    # última barra cerrada.
    cond_b = (ind["low_prev"] > ind["low_prev2"]) & (
        ind["close_frac_prev"] >= tercio_alto
    )

    # (c) descuento mínimo respecto de la apertura del día.
    cond_c = ind["descuento_actual_bps"] >= descuento_bps

    # (d) absorción: volumen de la última barra cerrada por encima de la
    # mediana de las últimas `barras_min` barras.
    cond_d = ind["volume_prev"] > ind["vol_median_prev"]

    entries = (cond_a & cond_b & cond_c & cond_d).fillna(False)

    # Salida: si el precio llega a la apertura del día (intrabarra), o en la
    # última barra esperada de la sesión (estimada con el día anterior, de
    # forma causal, nunca con datos del día en curso).
    toco_apertura = df["high"] >= ind["day_open"]
    ultima_barra_esperada = (bar_number + 1) >= ind["bars_esperadas_hoy"]

    exits = (toco_apertura | ultima_barra_esperada).fillna(False)

    return entries.astype(bool), exits.astype(bool)