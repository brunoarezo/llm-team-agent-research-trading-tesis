import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_activos": (0, 1, "int"),      # 0 = solo lunes; 1 = lunes y martes
    "hora_entrada": (0, 3, "int"),      # hora UTC de apertura de Tokio
    "ret_min": (-0.06, -0.005, "float"),# umbral de desplome semanal previo
    "hold_bars": (4, 30, "int"),        # barras (horas) hasta el cierre
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, dias_activos, hora_entrada, ret_min, hold_bars):
    idx = df.index
    hour = idx.hour
    dow = idx.dayofweek  # 0=lunes ... 4=viernes

    week_id = _week_id(idx)

    # Retorno de la semana previa COMPLETA y ya cerrada:
    # close de fin de semana anterior vs close de fin de la semana antes de esa.
    close = df["close"]
    week_close = close.groupby(week_id).transform("last")
    # último valor de week_close observado hasta la barra actual, por semana:
    # usamos el último cierre disponible de cada semana ya finalizada.
    unique_weeks = pd.Series(week_id).drop_duplicates().values
    week_last_close = close.groupby(week_id).last()  # cierre final de cada semana (conocido solo al terminar esa semana)

    # Para cada barra, la "semana previa completa" es week_id - 1 en secuencia de semanas observadas.
    # Construimos un mapeo ordenado de semanas a su cierre final.
    week_order = pd.Index(week_last_close.index).sort_values()
    close_by_pos = week_last_close.reindex(week_order)
    pos_of_week = pd.Series(np.arange(len(week_order)), index=week_order)

    cur_week_pos = pd.Series(week_id, index=idx).map(pos_of_week)
    prev_week_pos = cur_week_pos - 1
    prev2_week_pos = cur_week_pos - 2

    prev_week_final_close = prev_week_pos.map(
        lambda p: close_by_pos.iloc[int(p)] if pd.notna(p) and 0 <= int(p) < len(close_by_pos) else np.nan
    )
    prev2_week_final_close = prev2_week_pos.map(
        lambda p: close_by_pos.iloc[int(p)] if pd.notna(p) and 0 <= int(p) < len(close_by_pos) else np.nan
    )

    ret_prev_week = (prev_week_final_close - prev2_week_final_close) / prev2_week_final_close

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["dow"] = dow
    out["ret_prev_week"] = ret_prev_week.values
    out["bars_since_entry_window"] = 0  # placeholder continuo informativo
    return out


def generate_signals(df, dias_activos, hora_entrada, ret_min, hold_bars):
    ind = indicators(df, dias_activos, hora_entrada, ret_min, hold_bars)

    max_dow = 0 if dias_activos == 0 else 1  # 0: solo lunes; 1: lunes+martes
    dias_validos = ind["dow"] <= max_dow

    es_hora_entrada = ind["hour"] == hora_entrada

    no_desplome = ind["ret_prev_week"] > ret_min
    # si no hay dato de semana previa, no se opera (evita mirar al futuro / NaN traicionero)
    no_desplome = no_desplome & ind["ret_prev_week"].notna()

    entries = dias_validos & es_hora_entrada & no_desplome

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits