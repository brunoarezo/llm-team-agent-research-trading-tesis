import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),
    "hora_salida": (0, 10, "int"),
    "atr_n": (5, 30, "int"),
    "mult_atr": (0.5, 3.0, "float"),
}


def indicators(df, hora_cierre, hora_salida, atr_n, mult_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Rango de la sesión en curso: ventana móvil de 24 horas que termina en la
    # barra actual (no usa nada posterior a la barra actual).
    daily_range = (
        high.rolling(24, min_periods=24).max() - low.rolling(24, min_periods=24).min()
    )

    # ATR diario de referencia: promedio del rango diario de los "atr_n" días
    # PREVIOS, excluyendo explícitamente el día en curso (shift hacia atrás en
    # el tiempo, es decir, usando solo información ya conocida).
    atr_level = (
        daily_range.rolling(atr_n * 24, min_periods=atr_n * 24).mean().shift(24)
    )

    # Retorno de la sesión que acaba de cerrar (últimas 24h hasta la barra actual).
    session_return = close - close.shift(24)

    ratio = session_return.abs() / atr_level.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["atr_n"] = atr_level
    out["return_atr_ratio"] = ratio
    out["hour"] = df.index.hour
    out["dayofweek"] = df.index.dayofweek
    return out


def generate_signals(df, hora_cierre, hora_salida, atr_n, mult_atr):
    ind = indicators(df, hora_cierre, hora_salida, atr_n, mult_atr)

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    is_close_bar = hour == hora_cierre
    is_tue_wed_thu = dow.isin([1, 2, 3])  # martes=1, miércoles=2, jueves=3

    # El retorno de la sesión ya cerrada no debe ser extremo: debe estar
    # dentro de mult_atr veces el ATR_n diario (calculado con días previos).
    not_extreme = (ind["return_atr_ratio"] <= mult_atr).fillna(False)

    entries = (is_close_bar & is_tue_wed_thu & not_extreme).fillna(False)

    # Salida incondicional por tiempo: primera barra cuya hora alcanza/supera
    # la hora_salida declarada de la sesión asiática del día siguiente.
    exits = (hour == hora_salida).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits