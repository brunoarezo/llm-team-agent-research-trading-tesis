import pandas as pd
import numpy as np

# Combinaciones predefinidas de dias de la semana (0=lunes ... 4=viernes)
# con flujo estructural de rebalanceo institucional concentrado.
_COMBOS = [
    [0, 1, 2],        # 0: lun-mar-mie
    [1, 2, 3],        # 1: mar-mie-jue
    [2, 3, 4],        # 2: mie-jue-vie
    [0, 1],           # 3: lun-mar
    [1, 2],           # 4: mar-mie
    [2, 3],           # 5: mie-jue
    [3, 4],           # 6: jue-vie
    [0, 4],           # 7: lun-vie
    [0, 1, 2, 3],     # 8: lun a jue
    [1, 2, 3, 4],     # 9: mar a vie
]

PARAM_SPACE = {
    "dias_sel": (0, 9, "int"),
    "umbral_dia": (-0.02, 0.01, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, dias_sel, umbral_dia, hold_bars):
    idx = df.index

    # Clave de dia (normalizada) y hora de cada barra.
    dates = pd.Series(idx.normalize(), index=idx)
    hours = pd.Series(idx.hour, index=idx)
    weekday = pd.Series(idx.dayofweek, index=idx)

    # Apertura del dia: primer valor del grupo, ya ocurrido en o antes de
    # cada barra del mismo dia -> no usa informacion futura.
    day_open = df["open"].groupby(dates).transform("first")
    day_return = df["close"] / day_open - 1.0

    # Hora de cierre de sesion estimada a partir del dia ANTERIOR
    # (shift(1) sobre un resumen por dia, nunca sobre la barra actual ni
    # sobre dias futuros). Esto evita mirar el resto del dia en curso.
    day_max_hour = hours.groupby(dates).max()
    prev_day_max_hour = day_max_hour.shift(1)
    prev_day_max_hour_per_row = dates.map(prev_day_max_hour)

    hour_diff = hours.astype(float) - prev_day_max_hour_per_row.astype(float)
    is_session_close = (hour_diff == 0).astype(float)

    out = pd.DataFrame(
        {
            "weekday": weekday.astype(float),
            "day_return": day_return,
            "hour_diff": hour_diff,
            "is_session_close": is_session_close,
        },
        index=idx,
    )
    return out


def generate_signals(df, dias_sel, umbral_dia, hold_bars):
    ind = indicators(df, dias_sel, umbral_dia, hold_bars)

    combo_idx = int(round(dias_sel)) % len(_COMBOS)
    selected_days = _COMBOS[combo_idx]

    weekday = ind["weekday"]
    is_close = ind["is_session_close"] > 0.5
    day_return = ind["day_return"]

    day_mask = weekday.isin(selected_days)
    raw_entries = is_close & day_mask & (day_return < umbral_dia)
    entries = raw_entries.fillna(False).astype(bool)

    # La salida es una extension temporal de la propia entrada, desplazada
    # hacia adelante en el tiempo usando solo informacion ya conocida en el
    # momento de la entrada (shift positivo = mirar hacia atras en el
    # historial relativo a la fila actual, nunca hacia adelante).
    hold = int(round(hold_bars))
    exits = entries.shift(hold, fill_value=False).astype(bool)

    return entries, exits