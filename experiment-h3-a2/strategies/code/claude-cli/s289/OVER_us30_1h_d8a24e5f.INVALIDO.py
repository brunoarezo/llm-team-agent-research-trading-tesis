import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "caida_max": (0.02, 0.08, "float"),
}


def indicators(df, sma_n, caida_max):
    close = df["close"]

    # Reconstrucción de cierres diarios a partir de barras horarias:
    # el último close observado de cada día calendario.
    day = close.index.normalize()
    daily_close = close.groupby(day).transform("last")
    is_day_last_bar = close.index == close.groupby(day).transform(
        lambda s: s.index[-1]
    )

    # Serie de cierres diarios únicos (una fila por día, usando la última
    # barra observada hasta el momento, sin mirar al futuro).
    daily_close_unique = daily_close[is_day_last_bar]

    # SMA sobre cierres diarios reconstruidos, luego reexpandida a la
    # frecuencia horaria (ffill, nunca bfill) para alinear con df.
    sma_daily = daily_close_unique.rolling(sma_n, min_periods=sma_n).mean()
    sma = sma_daily.reindex(close.index).ffill()

    # Retorno cierre-a-cierre de la sesión previa completa (día calendario
    # anterior ya cerrado), expresado como serie continua alineada a df.
    prev_daily_close = daily_close_unique.shift(1)
    prev_prev_daily_close = daily_close_unique.shift(2)
    prev_session_return_daily = (prev_daily_close / prev_prev_daily_close) - 1.0
    prev_session_return = prev_session_return_daily.reindex(close.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["daily_close"] = daily_close
    out["sma"] = sma
    out["prev_session_return"] = prev_session_return
    out["is_day_last_bar"] = is_day_last_bar
    out["caida_max_umbral"] = -float(caida_max)
    return out


def generate_signals(df, sma_n, caida_max):
    ind = indicators(df, sma_n, caida_max)
    close = df["close"]

    day = close.index.normalize()
    is_last_bar_of_day = ind["is_day_last_bar"]
    is_first_bar_of_day = close.index == close.groupby(day).transform(
        lambda s: s.index[0]
    )

    no_desplome_extremo = ind["prev_session_return"] >= -float(caida_max)
    tendencia_alcista = close > ind["sma"]

    entries = is_last_bar_of_day & no_desplome_extremo & tendencia_alcista
    entries = entries.fillna(False)

    exits = is_first_bar_of_day
    exits = exits.fillna(False)

    return entries, exits