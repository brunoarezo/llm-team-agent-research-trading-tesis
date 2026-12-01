import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_rango": (0.3, 0.9, "float"),   # posicion minima dentro del rango diario (0=low, 1=high) para entrar
    "ma_periodo": (5, 30, "int"),          # sesiones para la media movil de cierres diarios (filtro de tendencia)
    "min_rango_pct": (0.001, 0.02, "float"),  # rango diario minimo como fraccion del cierre, para descartar dias sin rango util
}


def indicators(df, umbral_rango, ma_periodo, min_rango_pct):
    idx = df.index
    date = pd.Series(idx.date, index=idx)

    # Barra de cierre de sesion de contado (16:00 ET) y barra de reapertura
    # (primera barra de un dia distinto al de la barra anterior, causal via shift(1)).
    is_session_close = (idx.hour == 16) & (idx.minute == 0)
    is_session_open = date.ne(date.shift(1))
    if len(is_session_open) > 0:
        is_session_open.iloc[0] = True

    # High/low del dia acumulados hasta la barra actual (no usa barras futuras).
    day_high = df["high"].groupby(date).cummax()
    day_low = df["low"].groupby(date).cummin()
    day_range = day_high - day_low
    close = df["close"]

    pos_in_range = (close - day_low) / day_range.replace(0.0, np.nan)
    range_pct = day_range / close.replace(0.0, np.nan)

    # Cierre diario solo definido en la barra de cierre de sesion; MA calculada
    # unicamente sobre esa subserie (una observacion por sesion completada).
    daily_close_only = close.where(is_session_close).dropna()
    daily_ma_only = daily_close_only.rolling(ma_periodo, min_periods=ma_periodo).mean()
    daily_ma = daily_ma_only.reindex(df.index)

    out = pd.DataFrame(
        {
            "pos_in_range": pos_in_range,
            "day_range_pct": range_pct,
            "daily_ma": daily_ma,
            "day_high": day_high,
            "day_low": day_low,
            "is_session_close": is_session_close.astype(float),
            "is_session_open": is_session_open.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_rango, ma_periodo, min_rango_pct):
    ind = indicators(df, umbral_rango, ma_periodo, min_rango_pct)
    close = df["close"]

    is_session_close = ind["is_session_close"] > 0.5
    is_session_open = ind["is_session_open"] > 0.5

    entries = (
        is_session_close
        & (ind["pos_in_range"] >= umbral_rango)
        & (ind["day_range_pct"] >= min_rango_pct)
        & (close >= ind["daily_ma"])
    ).fillna(False)

    # Salida incondicional en la primera barra de la sesion siguiente
    # (reapertura del contado); si esta ausente (festivo), es la primera
    # barra del siguiente dia disponible en el propio dataframe.
    exits = is_session_open.fillna(False)

    return entries, exits