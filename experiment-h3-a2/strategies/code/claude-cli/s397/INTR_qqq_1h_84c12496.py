import numpy as np
import pandas as pd

PARAM_SPACE = {
    "barras_antes_cierre": (1, 5, "int"),
    "umbral_debilidad": (0.001, 0.02, "float"),
    "hold_max": (1, 5, "int"),
}


def _session_building_blocks(df):
    """
    Construye, de forma estrictamente causal, la estructura de sesión
    (día natural, posición dentro del día, estadísticos del día previo).

    Reglas de causalidad respetadas:
      - "is_new_day" solo compara la fecha actual con la fecha de la barra
        ANTERIOR (shift(+1)), nunca con la siguiente.
      - El número de barras "típico" de un día y el cierre de la última
        barra del día previo se calculan a nivel de día y se desplazan
        un día hacia atrás (shift(+1) sobre la serie indexada por día),
        de modo que para cualquier barra del día D solo se usa
        información consolidada de días D-1, D-2, ... (nunca del propio
        día D ni de días futuros).
      - La posición dentro del día ("bars_in_day_so_far"), el máximo y el
        mínimo acumulados del día ("day_high_so_far", "day_low_so_far")
        se calculan con cumcount/cummax/cummin, que solo usan la barra
        actual y las anteriores del mismo día.
    """
    dates = pd.Series(pd.DatetimeIndex(df.index).normalize(), index=df.index)

    is_new_day = dates.ne(dates.shift(1))
    is_new_day.iloc[0] = True

    day_id = is_new_day.cumsum()

    # Estadísticos por día (se calculan sobre el día completo, pero más
    # abajo SOLO se consultan con un desplazamiento de un día hacia atrás,
    # por lo que nunca se usa información del día actual ni de días
    # futuros respecto de ninguna barra).
    size_per_day = df.groupby(day_id).size()
    last_close_per_day = df.groupby(day_id)["close"].last()

    prev_size_lookup = size_per_day.shift(1)
    typical_len_lookup = prev_size_lookup.expanding().median()
    prev_close_lookup = last_close_per_day.shift(1)

    typical_len = day_id.map(typical_len_lookup)
    prev_day_close = day_id.map(prev_close_lookup)

    bars_in_day_so_far = df.groupby(day_id).cumcount().astype(float)
    day_high_so_far = df.groupby(day_id)["high"].cummax()
    day_low_so_far = df.groupby(day_id)["low"].cummin()

    return {
        "is_new_day": is_new_day,
        "day_id": day_id,
        "typical_len": typical_len,
        "prev_day_close": prev_day_close,
        "bars_in_day_so_far": bars_in_day_so_far,
        "day_high_so_far": day_high_so_far,
        "day_low_so_far": day_low_so_far,
    }


def indicators(df, barras_antes_cierre, umbral_debilidad, hold_max):
    blocks = _session_building_blocks(df)

    typical_len = blocks["typical_len"]
    prev_day_close = blocks["prev_day_close"]
    bars_in_day_so_far = blocks["bars_in_day_so_far"]
    day_high_so_far = blocks["day_high_so_far"]
    day_low_so_far = blocks["day_low_so_far"]

    # Retorno de sesión acumulado hasta la barra ANTERIOR ya cerrada,
    # medido contra el cierre de la última barra del día previo.
    prev_close = df["close"].shift(1)
    session_return_so_far = prev_close / prev_day_close - 1.0

    # Posición del cierre actual dentro del rango alto-bajo del día
    # transcurrido hasta esta misma barra (incluyéndola).
    day_range = day_high_so_far - day_low_so_far
    position_in_range = (df["close"] - day_low_so_far) / day_range.replace(0.0, np.nan)

    typical_len_round = typical_len.round()
    last_bar_pos_est = typical_len_round - 1.0
    entry_target_pos = last_bar_pos_est - float(barras_antes_cierre)
    exit_forced_pos = np.minimum(last_bar_pos_est, entry_target_pos + float(hold_max))

    out = pd.DataFrame(index=df.index)
    out["typical_len"] = typical_len
    out["last_bar_pos_est"] = last_bar_pos_est
    out["bars_in_day_so_far"] = bars_in_day_so_far
    out["entry_target_pos"] = entry_target_pos
    out["exit_forced_pos"] = exit_forced_pos
    out["session_return_so_far"] = session_return_so_far
    out["position_in_range"] = position_in_range
    out["is_new_day"] = blocks["is_new_day"].astype(float)
    out["umbral_debilidad"] = float(umbral_debilidad)
    return out


def generate_signals(df, barras_antes_cierre, umbral_debilidad, hold_max):
    ind = indicators(df, barras_antes_cierre, umbral_debilidad, hold_max)

    bars_in_day_so_far = ind["bars_in_day_so_far"]
    entry_target_pos = ind["entry_target_pos"]
    exit_forced_pos = ind["exit_forced_pos"]
    session_return_so_far = ind["session_return_so_far"]
    position_in_range = ind["position_in_range"]
    is_new_day = ind["is_new_day"] > 0.5
    typical_len = ind["typical_len"]

    valid_day = typical_len.notna() & (entry_target_pos >= 0)

    is_entry_pos = bars_in_day_so_far.eq(entry_target_pos) & valid_day
    is_weak_session = session_return_so_far < -float(umbral_debilidad)
    is_lower_third = position_in_range <= (1.0 / 3.0)

    entries = (is_entry_pos & is_weak_session & is_lower_third).fillna(False)

    is_exit_pos = bars_in_day_so_far.eq(exit_forced_pos) & valid_day
    # Red de seguridad: jamás mantener la posición a través del hueco
    # overnight, aunque la estimación del largo de sesión falle.
    exits = (is_exit_pos | is_new_day).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits