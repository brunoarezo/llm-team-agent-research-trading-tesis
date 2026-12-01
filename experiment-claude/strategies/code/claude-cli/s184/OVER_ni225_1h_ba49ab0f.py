import pandas as pd

PARAM_SPACE = {
    "hora_apertura": (4, 14, "int"),
    "hora_cierre": (10, 20, "int"),
    "hold_bars": (0, 4, "int"),
    "filtro_rango": (1.0, 5.0, "float"),
}


def indicators(df, hora_apertura, hora_cierre, hold_bars, filtro_rango):
    hour = df.index.hour
    date_key = df.index.normalize()

    # Rango intradía de la sesión de contado en curso: máximo/mínimo
    # acumulado SOLO dentro de las horas de sesión, reiniciado cada día.
    in_session = (hour >= hora_apertura) & (hour <= hora_cierre)
    high_in = df["high"].where(in_session)
    low_in = df["low"].where(in_session)
    session_high = high_in.groupby(date_key).cummax()
    session_low = low_in.groupby(date_key).cummin()
    session_range = session_high - session_low

    # Rango final de cada sesión, tomado únicamente en la barra de cierre
    # (ya cerrada) de esa sesión.
    cierre_mask = hour == hora_cierre
    range_at_cierre = session_range.where(cierre_mask)

    # Mediana de los 20 rangos de sesión PREVIOS (excluye la sesión actual)
    # calculada sobre la subserie dispersa de cierres de sesión, y luego
    # realineada al índice completo. Nunca usa información futura.
    range_only = range_at_cierre.dropna()
    median_prev20 = range_only.rolling(window=20, min_periods=10).median().shift(1)
    median_range_20 = median_prev20.reindex(df.index)

    range_ratio = range_at_cierre / median_range_20

    out = pd.DataFrame(index=df.index)
    out["session_high"] = session_high
    out["session_low"] = session_low
    out["session_range"] = session_range
    out["median_range_20"] = median_range_20
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, hora_apertura, hora_cierre, hold_bars, filtro_rango):
    ind = indicators(df, hora_apertura, hora_cierre, hold_bars, filtro_rango)

    hour = df.index.hour
    cierre_mask = pd.Series(hour == hora_cierre, index=df.index)
    apertura_mask = pd.Series(hour == hora_apertura, index=df.index)

    range_at_cierre = ind["session_range"].where(cierre_mask)
    median_range_20 = ind["median_range_20"]

    # Filtro de participación: si aún no hay 20 sesiones de historia, el
    # filtro queda inactivo (no bloquea). Si hay historia, exige que el
    # rango recién cerrado no supere filtro_rango veces la mediana previa.
    filtro_ok = median_range_20.isna() | (range_at_cierre <= filtro_rango * median_range_20)

    entries = (cierre_mask & filtro_ok).fillna(False).astype(bool)

    # Salida puramente calendaria: hold_bars barras después de la barra de
    # reapertura de la sesión japonesa. shift positivo (rezago) es causal:
    # en la barra actual solo miramos si, hace hold_bars barras, esa barra
    # era la de reapertura.
    exits = apertura_mask.shift(hold_bars, fill_value=False).fillna(False).astype(bool)

    return entries, exits