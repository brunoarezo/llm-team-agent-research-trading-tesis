import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (10, 100, "int"),
    "atr_len": (5, 50, "int"),
    "atr_cap": (1.0, 5.0, "float"),
    "session_close_hour": (14, 23, "int"),
}


def indicators(df, trend_len, atr_len, atr_cap, session_close_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_median_500 = atr.rolling(500, min_periods=atr_len).median()

    hour = pd.Series(df.index.hour, index=df.index)
    is_session_close_bar = (hour == session_close_hour).astype(float)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "atr_median_500": atr_median_500,
            "is_session_close_bar": is_session_close_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_len, atr_len, atr_cap, session_close_hour):
    ind = indicators(df, trend_len, atr_len, atr_cap, session_close_hour)

    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    # La hora de cierre de sesión es un dato de calendario conocido de
    # antemano (horario de negociación del instrumento), no información
    # futura: cada barra sabe su propia hora en el momento de su cierre.
    is_session_close_bar = hour == session_close_hour

    trend_ok = close > ind["sma_trend"]
    vol_ok = ind["atr"] <= atr_cap * ind["atr_median_500"]

    entries = (is_session_close_bar & trend_ok & vol_ok).fillna(False)

    # La salida es, por construcción, la barra inmediatamente posterior a
    # una entrada: usar shift(1) solo mira hacia atrás (la barra actual
    # consulta si la barra ANTERIOR disparó entrada), nunca hacia adelante.
    exits = entries.shift(1, fill_value=False)

    return entries, exits