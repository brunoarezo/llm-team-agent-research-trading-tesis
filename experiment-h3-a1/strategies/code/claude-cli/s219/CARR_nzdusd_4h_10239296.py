import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Carry premium NZDUSD: tenencia semanal larga del kiwi con filtro de
# tendencia de largo plazo.
#
# Racional: el carry es una prima que se cobra por TENENCIA (swap diario
# positivo del NZD), no por acertar la dirección. Por eso la entrada es
# calendárica (primera barra de la semana) y no depende de ningún oscilador.
# El único filtro es una media móvil larga que evita mantener la posición
# cuando el mercado está en fase de liquidación del carry (el momento en que
# la prima acumulada se devuelve de golpe).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    # Longitud de la media móvil de tendencia (en barras de 4h). ~50 barras
    # de 4h son poco más de 8 sesiones; se deja un rango amplio alrededor.
    "trend_len": (10, 100, "int"),
    # Hora (0-23) a partir de la cual, en la barra del viernes, se considera
    # que estamos en la ventana de cierre semanal. Se acota a <=20 porque
    # cualquier rejilla de barras de 4h (offset 0 a 3h) tiene siempre una
    # barra cuya hora cae en [20,24), de modo que el cierre semanal se
    # dispara siempre sin importar el desfase horario del proveedor de datos.
    "exit_hour": (10, 20, "int"),
}


def _week_start_and_friday_close(df, exit_hour):
    """Calcula, sin usar información futura, la barra de inicio de semana
    (primera barra tras un cambio de día distinto de lunes -> lunes) y la
    ventana de cierre del viernes (hora fija, calendario, conocida en el
    momento de la propia barra)."""
    dow = pd.Series(df.index.dayofweek, index=df.index)   # 0=lunes ... 6=domingo
    hour = pd.Series(df.index.hour, index=df.index)

    prev_dow = dow.shift(1).fillna(-1)  # solo mira hacia atrás (pasado)
    is_week_start = (dow == 0) & (prev_dow != 0)

    is_friday_close = (dow == 4) & (hour >= exit_hour)

    return is_week_start, is_friday_close


def indicators(df, trend_len, exit_hour):
    close = df["close"]

    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()
    close_above_sma = close > sma_trend
    close_below_sma = close < sma_trend

    is_week_start, is_friday_close = _week_start_and_friday_close(df, exit_hour)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["close_above_sma"] = close_above_sma.astype(float)
    out["close_below_sma"] = close_below_sma.astype(float)
    out["is_week_start"] = is_week_start.astype(float)
    out["is_friday_close"] = is_friday_close.astype(float)
    return out


def generate_signals(df, trend_len, exit_hour):
    close = df["close"]
    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()

    is_week_start, is_friday_close = _week_start_and_friday_close(df, exit_hour)

    close_above_sma = close > sma_trend
    close_below_sma = close < sma_trend

    # Entrada: solo en la primera barra de la semana, y solo si el carry no
    # está en fase de liquidación (precio por encima de la tendencia larga).
    entries = is_week_start & close_above_sma

    # Salida: cierre calendárico del viernes, o corte anticipado si el precio
    # rompe por debajo de la tendencia larga (liquidación del carry).
    exits = is_friday_close | close_below_sma

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits