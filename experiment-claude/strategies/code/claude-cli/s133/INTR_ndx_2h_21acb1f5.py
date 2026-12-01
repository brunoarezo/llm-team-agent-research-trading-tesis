import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (10, 100, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.5, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def _session_close_hour(df):
    # Hora de reloj (metadata del índice, no dato de precio futuro) en la que
    # termina la última barra de 2h de cada día calendario. Es una constante
    # estructural del calendario de contado (fija, no depende de precios
    # futuros), análoga a conocer de antemano el horario de la bolsa.
    idx = df.index
    day_id = idx.floor("D")
    hours = pd.Series(idx.hour, index=idx)
    last_hour_each_day = hours.groupby(day_id).last()
    return int(last_hour_each_day.mode().iloc[0])


def indicators(df, trend_ma, atr_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Filtro de régimen alcista: SMA de cierres.
    sma_trend = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    # Rango verdadero (true range) y ATR, solo con datos hasta la barra actual.
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = np.maximum(np.maximum(tr1, tr2), tr3)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    # Marca de "última barra de 2h dentro del horario de contado" fijada por
    # la estructura del calendario, sin parámetro libre de hora.
    close_hour = _session_close_hour(df)
    is_session_close_bar = (df.index.hour == close_hour).astype(float)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "true_range": true_range,
            "is_session_close_bar": is_session_close_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_ma, atr_n, atr_mult, hold_bars):
    ind = indicators(df, trend_ma, atr_n, atr_mult, hold_bars)
    close = df["close"]

    is_close_bar = ind["is_session_close_bar"] > 0.5
    uptrend = close > ind["sma_trend"]
    calm_bar = ind["true_range"] <= (atr_mult * ind["atr"])

    entries = (is_close_bar & uptrend & calm_bar).fillna(False).astype(bool)

    # Salida hold_bars barras después de la entrada (mantiene el tramo
    # overnight más el arranque de la sesión siguiente). shift positivo mira
    # hacia atrás en el tiempo, no hacia adelante.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits