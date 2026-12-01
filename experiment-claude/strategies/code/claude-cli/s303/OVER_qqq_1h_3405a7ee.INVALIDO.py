import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_pct": (0.05, 0.45, "float"),
    "max_rango_k": (1.0, 5.0, "float"),
    "dias_mediana": (10, 40, "int"),
    "hold_max": (1, 5, "int"),
}


def _bloques_diarios(df):
    """Construye estructuras auxiliares de sesión sin usar información futura:
    la fecha de cada barra y su posición dentro del día ya son conocidas en
    el instante en que la barra se forma (no dependen del precio de barras
    posteriores)."""
    day_id = df.index.normalize()
    grp = df.groupby(day_id)

    # rango del día acumulado SOLO con barras ya cerradas de esa sesión
    day_high_running = grp["high"].cummax()
    day_low_running = grp["low"].cummin()

    # posición dentro de la sesión (calendario conocido de antemano, no precio)
    cumcount = grp.cumcount()
    size = grp["close"].transform("size")
    es_cierre_sesion = cumcount == (size - 1)

    return day_id, day_high_running, day_low_running, es_cierre_sesion


def indicators(df, cierre_pct, max_rango_k, dias_mediana, hold_max):
    day_id, day_high_running, day_low_running, es_cierre_sesion = _bloques_diarios(df)

    rango_dia_running = day_high_running - day_low_running
    close_pos = (df["close"] - day_low_running) / rango_dia_running.replace(0, np.nan)

    # rango completo por día (solo válido/observable en la barra de cierre)
    daily_high = df.groupby(day_id)["high"].max()
    daily_low = df.groupby(day_id)["low"].min()
    daily_range = daily_high - daily_low

    # mediana de los últimos N días, usando SOLO días anteriores (shift positivo = pasado)
    mediana_prev = daily_range.rolling(dias_mediana, min_periods=5).median().shift(1)
    mediana_prev_bar = day_id.map(mediana_prev)

    ratio_rango = rango_dia_running / mediana_prev_bar.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["close_pos_dia"] = close_pos
    out["rango_dia_running"] = rango_dia_running
    out["mediana_rango_prev"] = mediana_prev_bar
    out["ratio_rango"] = ratio_rango
    out["es_cierre_sesion"] = es_cierre_sesion.astype(float)
    return out


def generate_signals(df, cierre_pct, max_rango_k, dias_mediana, hold_max):
    ind = indicators(df, cierre_pct, max_rango_k, dias_mediana, hold_max)

    es_cierre_sesion = ind["es_cierre_sesion"] > 0.5
    cierre_debil = ind["close_pos_dia"] < cierre_pct
    rango_normal = ind["ratio_rango"] <= max_rango_k

    entries = (
        es_cierre_sesion
        & cierre_debil
        & rango_normal
        & ind["mediana_rango_prev"].notna()
        & ind["close_pos_dia"].notna()
    ).fillna(False)

    # salida: cierre de la primera barra de la sesión siguiente, o hold_max
    # barras después de la entrada si hold_max > 1 (nunca menos de 1 barra)
    hold = max(int(hold_max), 1)
    exits = entries.shift(hold).fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits