import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "friday_bars": (2, 8, "int"),
    "trend_ma": (40, 260, "int"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, friday_bars, trend_ma, hold_bars):
    close = df["close"]

    # Retorno acumulado de las ultimas `friday_bars` barras (solo pasado,
    # ningun shift negativo ni ventana centrada).
    friday_return = close.pct_change(friday_bars)

    # Tendencia de fondo.
    sma_trend = close.rolling(trend_ma).mean()

    # Atributos propios de la marca de tiempo de la barra actual (no son
    # datos de precio futuros: son el calendario de la propia barra, ya
    # conocido en el instante de su cierre).
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hr = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(index=df.index)
    out["friday_return"] = friday_return
    out["sma_trend"] = sma_trend
    out["dayofweek"] = dow
    out["hour"] = hr
    return out


def generate_signals(df, friday_bars, trend_ma, hold_bars):
    close = df["close"]
    ind = indicators(df, friday_bars, trend_ma, hold_bars)

    dow = ind["dayofweek"]
    hr = ind["hour"]

    # "Ultima barra disponible de la semana": se identifica unicamente por
    # los atributos de SU PROPIA marca de tiempo (viernes, tramo horario
    # final de la sesion), sin mirar ninguna barra futura.
    is_late_friday = (dow == 4) & (hr >= 20)

    retroceso_viernes = ind["friday_return"] < 0
    tendencia_intacta = close > ind["sma_trend"]

    entries = (is_late_friday & retroceso_viernes & tendencia_intacta).fillna(False)

    # La barra inmediatamente posterior a la de entrada (el viernes tarde)
    # es, por construccion del calendario, la primera barra disponible de la
    # nueva semana (no hay barras durante el fin de semana). La salida se
    # fija `hold_bars` barras despues de esa primera barra: es decir,
    # 1 + hold_bars barras despues de la entrada. Usamos un shift POSITIVO
    # (mirar hacia atras desde la barra actual), que es causal.
    exits = entries.shift(1 + hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits