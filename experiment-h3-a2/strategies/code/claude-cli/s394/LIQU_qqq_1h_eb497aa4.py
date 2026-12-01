import pandas as pd
import numpy as np

# Número fijo de barras de 1h en una sesión regular completa de EE. UU.
# (6.5 horas de sesión regular -> 7 barras de 1h). Es una constante de
# calendario/estructura de mercado, no un dato derivado de precios o
# volúmenes futuros.
SESSION_BARS = 7

PARAM_SPACE = {
    "barra_entrada": (2, 7, "int"),
    "umbral_caida": (0.001, 0.02, "float"),
    "umbral_act": (0.5, 2.5, "float"),
    "ventana_act": (5, 60, "int"),
}


def _session_components(df, barra_entrada):
    """Construye, de forma causal (sin usar barras futuras), las series
    necesarias: posición dentro del día, retorno de sesión hasta la barra
    previa, volumen acumulado de barras cerradas y el close medio de esas
    barras cerradas."""
    entry_pos = barra_entrada - 1  # índice 0-based de la barra de entrada

    idx = df.index
    day_key = pd.Series(pd.to_datetime(idx).date, index=idx)
    grp = df.groupby(day_key)

    # cumcount: contador corriente dentro del día, solo usa filas pasadas
    # y la actual del mismo día -> no hay lookahead.
    pos_in_day = grp.cumcount()

    # "first" del grupo siempre corresponde a la barra más temprana del día,
    # que es anterior (o igual) en el tiempo a cualquier barra del mismo día
    # -> no introduce información futura respecto de la barra evaluada.
    open_first = grp["open"].transform("first")

    # Acumulados causales (cumsum) dentro del día: en la fila i solo suman
    # filas 0..i del mismo día.
    vol_cum = grp["volume"].cumsum()
    close_cum = grp["close"].cumsum()

    # Suma / promedio de SOLO las barras ya cerradas antes de la fila actual
    # (se resta el valor de la propia barra actual del acumulado inclusive).
    sum_vol_prev = vol_cum - df["volume"]
    sum_close_prev = close_cum - df["close"]
    denom = pos_in_day.where(pos_in_day > 0, np.nan)
    mean_close_prev = sum_close_prev / denom

    # close de la barra inmediatamente previa (shift hacia atrás, permitido).
    close_prev_bar = df["close"].shift(1)
    ret_sesion = close_prev_bar / open_first - 1.0

    is_entry_row = pos_in_day == entry_pos

    return {
        "day_key": day_key,
        "pos_in_day": pos_in_day,
        "ret_sesion": ret_sesion,
        "sum_vol_prev": sum_vol_prev,
        "mean_close_prev": mean_close_prev,
        "is_entry_row": is_entry_row,
        "entry_pos": entry_pos,
    }


def _actividad_relativa(comp, ventana_act):
    """Actividad relativa: volumen acumulado de barras cerradas de la sesión
    actual dividido por el promedio de ese mismo estadístico en los
    `ventana_act` días PREVIOS (nunca el día actual)."""
    day_key = comp["day_key"]
    is_entry_row = comp["is_entry_row"]
    sum_vol_prev = comp["sum_vol_prev"]

    # Valor del estadístico tomado únicamente en la fila de entrada de cada
    # día (NaN en el resto).
    entry_vals = sum_vol_prev.where(is_entry_row)

    # Serie con un valor por día (el de su propia barra de entrada).
    day_level = entry_vals.groupby(day_key).first()

    # Promedio móvil sobre los `ventana_act` días previos, desplazado un día
    # hacia atrás (shift positivo = pasado) para excluir el día actual.
    baseline_by_day = (
        day_level.rolling(window=ventana_act, min_periods=ventana_act)
        .mean()
        .shift(1)
    )

    baseline_full = day_key.map(baseline_by_day)
    act = sum_vol_prev / baseline_full
    return act


def indicators(df, barra_entrada, umbral_caida, umbral_act, ventana_act):
    comp = _session_components(df, barra_entrada)
    act = _actividad_relativa(comp, ventana_act)
    price_gap = df["close"] - comp["mean_close_prev"]

    out = pd.DataFrame(index=df.index)
    out["ret_sesion"] = comp["ret_sesion"]
    out["act_relativa"] = act
    out["close_vs_media_cerradas"] = price_gap
    out["pos_in_day"] = comp["pos_in_day"].astype(float)
    return out


def generate_signals(df, barra_entrada, umbral_caida, umbral_act, ventana_act):
    comp = _session_components(df, barra_entrada)
    act = _actividad_relativa(comp, ventana_act)

    entry_pos = comp["entry_pos"]
    pos_in_day = comp["pos_in_day"]
    is_entry_row = comp["is_entry_row"]

    # Solo es una barra de entrada válida si, dado el calendario fijo de
    # SESSION_BARS barras por sesión, queda al menos una barra posterior en
    # el mismo día para poder cerrar la operación (nunca overnight).
    barra_valida = (entry_pos >= 1) & (entry_pos < SESSION_BARS - 1)

    cond_caida = comp["ret_sesion"] < -umbral_caida
    cond_act = act > umbral_act
    cond_precio = df["close"] < comp["mean_close_prev"]

    entries = is_entry_row & barra_valida & cond_caida & cond_act & cond_precio
    entries = entries.fillna(False).astype(bool)

    # Salida forzosa en la última barra de la sesión (posición fija conocida
    # de antemano por el calendario, no depende de barras futuras de precio).
    exits = pos_in_day == (SESSION_BARS - 1)
    exits = exits.fillna(False).astype(bool)

    return entries, exits