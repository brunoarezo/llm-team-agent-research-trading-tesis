import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),     # hora UTC de cierre de la sesion americana (barra de entrada)
    "horas_sesion": (4, 12, "int"),     # duracion en horas de la sesion americana usada para medir el rango
    "hora_salida": (0, 6, "int"),       # hora UTC de apertura asiatica/europea temprana (barra de salida)
    "mult_rango": (0.5, 2.0, "float"),  # multiplicador sobre el rango medio historico para filtrar noches "tranquilas"
    "n_rango": (5, 30, "int"),          # dias previos usados para promediar el rango de sesion
}


def _compute(df, hora_cierre, horas_sesion, hora_salida, mult_rango, n_rango):
    high = df["high"]
    low = df["low"]

    # Rango verdadero de la ventana movil de horas_sesion barras terminando en cada barra (solo datos ya cerrados).
    roll_high = high.rolling(window=horas_sesion, min_periods=horas_sesion).max()
    roll_low = low.rolling(window=horas_sesion, min_periods=horas_sesion).min()
    session_range = roll_high - roll_low

    is_close_bar = pd.Series(df.index.hour == hora_cierre, index=df.index)
    is_exit_bar = pd.Series(df.index.hour == hora_salida, index=df.index)

    # Rango de la sesion americana solo evaluado en la barra de cierre; NaN en el resto.
    close_bar_range = session_range.where(is_close_bar)

    # Serie compacta solo con los valores conocidos en cada cierre historico, en orden temporal.
    known_ranges = close_bar_range.dropna()

    # Media de los n_rango cierres PREVIOS (shift(1) excluye el valor de hoy: sin fuga de futuro).
    avg_prior_known = known_ranges.shift(1).rolling(window=n_rango, min_periods=n_rango).mean()

    # Se lleva ese valor (conocido en el pasado) hacia adelante en el tiempo hasta el proximo dato conocido.
    avg_prior_range = avg_prior_known.reindex(df.index).ffill()

    threshold = mult_rango * avg_prior_range

    return session_range, close_bar_range, avg_prior_range, threshold, is_close_bar, is_exit_bar


def indicators(df, hora_cierre, horas_sesion, hora_salida, mult_rango, n_rango):
    session_range, close_bar_range, avg_prior_range, threshold, is_close_bar, is_exit_bar = _compute(
        df, hora_cierre, horas_sesion, hora_salida, mult_rango, n_rango
    )

    out = pd.DataFrame(index=df.index)
    out["session_range"] = session_range
    out["close_bar_range"] = close_bar_range
    out["avg_prior_range"] = avg_prior_range
    out["threshold"] = threshold
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_exit_bar"] = is_exit_bar.astype(float)
    return out


def generate_signals(df, hora_cierre, horas_sesion, hora_salida, mult_rango, n_rango):
    session_range, close_bar_range, avg_prior_range, threshold, is_close_bar, is_exit_bar = _compute(
        df, hora_cierre, horas_sesion, hora_salida, mult_rango, n_rango
    )

    # Rango contenido: la sesion americana recien cerrada se movio menos que el umbral relativo a su historia.
    contained = close_bar_range < threshold

    entries = (is_close_bar & contained).fillna(False).astype(bool)
    exits = is_exit_bar.fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits