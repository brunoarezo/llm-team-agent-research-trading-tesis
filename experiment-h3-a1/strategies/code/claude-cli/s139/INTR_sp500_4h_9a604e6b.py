import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.002, 0.03, "float"),
    "tercio_rango": (0.15, 0.50, "float"),
    "tendencia_n": (20, 150, "int"),
    "hold_bars": (2, 14, "int"),
}


def indicators(df, umbral_ret, tercio_rango, tendencia_n, hold_bars):
    """
    Valores continuos intermedios de la estrategia:
      - day_open / day_high_acum / day_low_acum: agregados de la jornada
        calculados de forma causal (el open es el primero del día -conocido
        desde que empieza-, y los acumulados max/min solo usan barras ya
        cerradas dentro del mismo día, vía cummax/cummin).
      - day_return: retorno de la jornada hasta la barra actual.
      - day_range / close_pos_in_range: rango de la jornada hasta la barra
        actual y posición relativa del cierre dentro de ese rango.
      - sma_trend: media móvil de tendencia sobre 'tendencia_n' barras.
      - is_wednesday / is_last_bar_of_day: flags de calendario (hora del
        reloj y día de la semana), metadatos del índice temporal ya
        conocidos en el momento de cada barra, no precios futuros.
    """
    day_key = df.index.normalize()

    day_open = df.groupby(day_key)["open"].transform("first")
    day_high_acum = df.groupby(day_key)["high"].cummax()
    day_low_acum = df.groupby(day_key)["low"].cummin()

    day_close = df["close"]
    day_return = day_close / day_open - 1.0

    day_range = day_high_acum - day_low_acum
    day_range_safe = day_range.replace(0.0, np.nan)
    close_pos_in_range = (day_close - day_low_acum) / day_range_safe

    sma_trend = df["close"].rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    hour_of_day = df.index.hour
    last_hour = df.index.hour.max()  # hora fija de cierre de sesión de la grilla del feed
    is_last_bar_of_day = pd.Series(hour_of_day == last_hour, index=df.index).astype(int)
    is_wednesday = pd.Series(df.index.dayofweek == 2, index=df.index).astype(int)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["day_high_acum"] = day_high_acum
    out["day_low_acum"] = day_low_acum
    out["day_return"] = day_return
    out["day_range"] = day_range
    out["close_pos_in_range"] = close_pos_in_range
    out["sma_trend"] = sma_trend
    out["is_wednesday"] = is_wednesday
    out["is_last_bar_of_day"] = is_last_bar_of_day
    # umbral_ret, tercio_rango y hold_bars no generan columnas propias porque
    # son umbrales/offsets aplicados sobre estas series, no series nuevas.
    return out


def generate_signals(df, umbral_ret, tercio_rango, tendencia_n, hold_bars):
    ind = indicators(df, umbral_ret, tercio_rango, tendencia_n, hold_bars)

    is_wednesday = ind["is_wednesday"].astype(bool)
    is_last_bar_of_day = ind["is_last_bar_of_day"].astype(bool)

    # Cierre débil: retorno de la jornada muy negativo (umbral_ret mueve el disparo)
    weak_close = (ind["day_return"] < -umbral_ret).fillna(False)

    # Cierre en el tercio inferior del rango de la jornada (tercio_rango mueve el disparo)
    lower_third = (ind["close_pos_in_range"] <= tercio_rango).fillna(False)

    # Filtro de contexto: no comprar caídas dentro de tendencia bajista estructural
    uptrend_filter = (df["close"] > ind["sma_trend"]).fillna(False)

    entries = is_wednesday & is_last_bar_of_day & weak_close & lower_third & uptrend_filter
    entries = entries.fillna(False).astype(bool)

    # Salida incondicional por tiempo: hold_bars barras después de la entrada
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits