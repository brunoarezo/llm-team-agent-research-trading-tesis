import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_pct": (0.1, 2.0, "float"),
    "tp_pct": (0.3, 4.0, "float"),
    "dia_salida": (2, 3, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(str) + "-" + iso["week"].astype(str)


def indicators(df, umbral_pct, tp_pct, dia_salida):
    week = _week_id(df.index)
    dow = df.index.dayofweek  # 0=lunes ... 6=domingo

    # cierre de la última barra de la semana anterior, conocido en tiempo real
    prev_week_last_close = df["close"].where(week != week.shift(1)).ffill().shift(1)

    # marca de primera barra hábil de cada semana (lunes o primer día disponible)
    is_first_of_week = week != week.shift(1)

    # variación desde el cierre de la semana previa hasta el cierre actual,
    # solo relevante en la primera barra de la semana
    var_pct = (df["close"] - prev_week_last_close) / prev_week_last_close * 100.0
    var_pct_primer_dia = var_pct.where(is_first_of_week)

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week
    out["dow"] = dow
    out["is_first_of_week"] = is_first_of_week
    out["prev_week_last_close"] = prev_week_last_close
    out["var_pct_primer_dia"] = var_pct_primer_dia
    return out


def generate_signals(df, umbral_pct, tp_pct, dia_salida):
    ind = indicators(df, umbral_pct, tp_pct, dia_salida)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    week_id = ind["week_id"].values
    dow = ind["dow"].values
    is_first = ind["is_first_of_week"].values
    var_first = ind["var_pct_primer_dia"].values
    close = df["close"].values

    in_position = False
    entry_price = 0.0
    entry_week = None

    for i in range(n):
        if not in_position:
            # posible entrada: primera barra hábil de la semana, con caída suficiente
            if is_first[i] and not np.isnan(var_first[i]) and var_first[i] < -abs(umbral_pct):
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_week = week_id[i]
        else:
            # aún dentro de la semana de entrada
            misma_semana = week_id[i] == entry_week
            if not misma_semana:
                # seguridad: si por algún motivo cambia la semana sin haber salido,
                # se cierra en la primera barra de la nueva semana
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                entry_week = None
                continue

            take_profit = (close[i] - entry_price) / entry_price * 100.0 >= tp_pct
            dia_objetivo = dow[i] >= dia_salida

            if take_profit or dia_objetivo:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                entry_week = None

    return entries, exits