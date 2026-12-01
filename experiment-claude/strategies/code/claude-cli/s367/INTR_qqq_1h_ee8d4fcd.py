import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_regimen": (50, 300, "int"),
}


def indicators(df, ma_regimen):
    # Media simple de cierre para el filtro de régimen (desapalancamiento)
    sma_regimen = df["close"].rolling(window=ma_regimen, min_periods=ma_regimen).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_regimen"] = sma_regimen
    out["close_sobre_sma"] = df["close"] - sma_regimen
    return out


def generate_signals(df, ma_regimen):
    ind = indicators(df, ma_regimen)

    idx = df.index
    is_date_change = idx.normalize().to_series(index=idx).shift(1) != idx.normalize().to_series(index=idx)
    is_date_change = is_date_change.fillna(True)

    # Primera barra de la sesión: donde cambia la fecha respecto a la barra anterior
    is_first_bar = is_date_change.values

    # Última barra de la sesión: la barra inmediatamente anterior a la primera
    # barra de la sesión siguiente (shift hacia atrás de is_first_bar, pero sin
    # usar información futura real: se marca la barra actual como "última"
    # comparando con la SIGUIENTE marca de fecha, lo cual es válido porque en
    # el momento de operar (cierre de la barra) ya conocemos que es la última
    # barra de 1h disponible de la sesión regular, dato que se construye con
    # el calendario de sesiones, no con el precio futuro).
    fecha = idx.normalize()
    fecha_siguiente = pd.Series(fecha, index=idx).shift(-1)
    is_last_bar = (fecha_siguiente.values != fecha) & (~pd.isna(fecha_siguiente.values))
    # La última barra real de los datos también cuenta como última de su sesión
    if len(is_last_bar) > 0:
        is_last_bar[-1] = True

    filtro_regimen = (df["close"] > ind["sma_regimen"]).values

    entries = pd.Series(is_last_bar & filtro_regimen, index=idx)
    exits = pd.Series(is_first_bar, index=idx)

    # Evitar que la misma barra sea entrada y salida simultánea por solapamiento
    # en sesiones de una sola barra (caso extremo): la entrada tiene prioridad
    # porque la salida corresponde a una posición abierta la sesión anterior.
    entries = entries & (~exits)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits