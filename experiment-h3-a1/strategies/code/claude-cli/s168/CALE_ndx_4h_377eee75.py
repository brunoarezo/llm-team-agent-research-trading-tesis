import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window_days": (1, 10, "int"),     # nº de sesiones hábiles previas al cierre de trimestre que forman la ventana de entrada
    "quarter_n": (40, 300, "int"),     # nº de barras de 4h usadas para medir el retorno del trimestre antes de que empiece la ventana
    "exit_offset": (0, 10, "int"),     # barras de 4h adicionales tras la primera barra del trimestre siguiente para salir
    "hold_max": (3, 120, "int"),       # nº máximo de barras de 4h que se mantiene la posición desde la entrada
}


def _quarter_calendar_features(df):
    """
    Construye, a partir únicamente de la fecha propia de cada barra (nunca de
    otras filas del futuro), las variables de calendario necesarias:
      - bd_to_qend: nº de días hábiles (lun-vie) desde la fecha de la barra
        hasta el último día natural del trimestre en curso, ambos inclusive.
        Es una función determinista de la propia fecha de la barra (se conoce
        el calendario de antemano), no depende de precios ni de filas futuras.
      - is_first_bar_of_quarter: marca la primera barra de cada trimestre,
        detectada comparando el trimestre de la barra actual con el de la
        barra ANTERIOR (shift(1), es decir, mirando hacia atrás).
    """
    idx = df.index
    dates = idx.normalize()
    quarter_period = dates.to_period("Q")
    quarter_end_date = quarter_period.end_time.normalize()

    date_arr = dates.values.astype("datetime64[D]")
    qend_arr = quarter_end_date.values.astype("datetime64[D]")
    bd_to_qend_arr = np.busday_count(date_arr, qend_arr + np.timedelta64(1, "D"))
    bd_to_qend = pd.Series(bd_to_qend_arr.astype(float), index=df.index)

    quarter_id = pd.Series(quarter_period.astype(str), index=df.index)
    prev_quarter_id = quarter_id.shift(1)  # barra anterior: información pasada, no futura
    is_first_bar_of_quarter = (quarter_id != prev_quarter_id).astype(float)
    if len(is_first_bar_of_quarter) > 0:
        is_first_bar_of_quarter.iloc[0] = 0.0  # la primera fila del dataset no es una transición real

    return bd_to_qend, is_first_bar_of_quarter


def indicators(df, window_days, quarter_n, exit_offset, hold_max):
    close = df["close"]

    bd_to_qend, is_first_bar_of_quarter = _quarter_calendar_features(df)

    # Ventana de entrada: últimas window_days sesiones hábiles del trimestre.
    in_window = ((bd_to_qend >= 1) & (bd_to_qend <= window_days)).astype(float)

    # Sesión inmediatamente anterior al inicio de la ventana (barras cerradas
    # antes de que la ventana empiece).
    pre_window = (bd_to_qend == (window_days + 1)).astype(float)

    # Retorno acumulado en quarter_n barras, calculado de forma puramente
    # retrospectiva (pct_change mira hacia atrás, nunca hacia adelante).
    quarter_return = close.pct_change(quarter_n)

    # Se congela el valor del retorno tal y como estaba en la última barra
    # previa al inicio de la ventana, y se propaga hacia adelante (ffill sólo
    # usa información pasada para rellenar el presente/futuro, nunca al revés).
    anchor_return = quarter_return.where(pre_window.astype(bool)).ffill()

    out = pd.DataFrame(
        {
            "bd_to_qend": bd_to_qend,
            "in_window": in_window,
            "pre_window": pre_window,
            "quarter_return": quarter_return,
            "anchor_return": anchor_return,
            "is_first_bar_of_quarter": is_first_bar_of_quarter,
        },
        index=df.index,
    )
    return out


def generate_signals(df, window_days, quarter_n, exit_offset, hold_max):
    ind = indicators(df, window_days, quarter_n, exit_offset, hold_max)

    in_window = ind["in_window"] > 0.5
    anchor_positive = ind["anchor_return"] > 0

    entries = (in_window & anchor_positive).fillna(False).astype(bool)

    # Salida por calendario: primera barra de 4h de la primera sesión del
    # trimestre siguiente, desplazada exit_offset barras hacia adelante.
    # shift(n) con n >= 0 sólo mira hacia atrás en el tiempo (causal): el
    # valor que hoy aparece en la posición i procede de la posición i-n.
    is_first_bar_of_quarter = ind["is_first_bar_of_quarter"] > 0.5
    exit_calendar = is_first_bar_of_quarter.shift(exit_offset).fillna(False).astype(bool)

    # Salida por tiempo máximo en cartera: hold_max barras después de cada
    # entrada (mismo mecanismo causal de shift positivo sobre la propia
    # señal de entrada).
    exit_hold = entries.shift(hold_max).fillna(False).astype(bool)

    exits = (exit_calendar | exit_hold).fillna(False).astype(bool)

    return entries, exits