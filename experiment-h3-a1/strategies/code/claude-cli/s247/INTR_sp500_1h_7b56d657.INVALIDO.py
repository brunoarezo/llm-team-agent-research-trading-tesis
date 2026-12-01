import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "week_ret_thr": (-0.02, 0.02, "float"),   # umbral sobre el retorno semanal previo (viernes vs viernes)
    "ret_thr": (0.0, 0.03, "float"),          # magnitud del retorno negativo exigido al viernes previo
    "hold_bars": (2, 30, "int"),              # barras horarias de permanencia máxima tras la entrada
    "stop_pct": (0.01, 0.10, "float"),        # stop de protección bajo el precio de entrada
}


def _weekly_features(df):
    """
    Construye, sin usar información futura, dos series continuas alineadas
    con cada barra:
      - week_ret: retorno del último viernes cerrado frente al viernes
        anterior a ese (retorno de la "semana previa completa").
      - fri_ret: retorno intradía del último viernes cerrado (cierre del
        viernes vs cierre del jueves anterior).
    Ambas se calculan con datos ya materializados en días estrictamente
    anteriores al día de la barra actual (para un lunes, el viernes previo
    ya cerró el viernes pasado).
    """
    day = pd.Series(df.index.normalize(), index=df.index)

    # Cierre de cada día de trading (última barra observada ese día).
    daily_close = df["close"].groupby(day).last()
    daily_close = daily_close.sort_index()

    dow = daily_close.index.dayofweek
    is_friday = dow == 4

    # Retorno diario "normal" (cierre vs cierre del día anterior de trading).
    daily_ret = daily_close.pct_change()

    # Cierres exclusivos de los viernes y su retorno semana-a-semana
    # (viernes actual vs viernes inmediatamente anterior).
    friday_close = daily_close[is_friday]
    friday_week_ret = friday_close.pct_change()

    # Para cada día calendario, "último viernes ya cerrado hasta esa fecha"
    # (propagación hacia adelante en el tiempo -> ninguna fuga de futuro).
    friday_marker = pd.Series(
        np.where(is_friday, daily_close.index.values, np.datetime64("NaT")),
        index=daily_close.index,
    )
    last_friday_date = friday_marker.ffill()

    mapped_week_ret = last_friday_date.map(friday_week_ret)
    mapped_fri_ret = last_friday_date.map(daily_ret)

    # Se traslada del nivel diario al nivel intradía (todas las barras del
    # mismo día calendario comparten el mismo valor, calculado con cierres
    # de días anteriores).
    week_ret_bar = day.map(mapped_week_ret)
    fri_ret_bar = day.map(mapped_fri_ret)

    return day, week_ret_bar, fri_ret_bar


def indicators(df, week_ret_thr, ret_thr, hold_bars, stop_pct):
    day, week_ret_bar, fri_ret_bar = _weekly_features(df)

    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)
    prev_day = day.shift(1)
    is_first_bar = day.ne(prev_day)
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["week_ret"] = week_ret_bar.astype(float)
    out["fri_ret"] = fri_ret_bar.astype(float)
    out["is_monday_open"] = (is_monday & is_first_bar).astype(float)
    return out


def generate_signals(df, week_ret_thr, ret_thr, hold_bars, stop_pct):
    ind = indicators(df, week_ret_thr, ret_thr, hold_bars, stop_pct)

    day = pd.Series(df.index.normalize(), index=df.index)
    day_vals = day.values

    entry_condition = (ind["week_ret"] < week_ret_thr) | (ind["fri_ret"] < -ret_thr)
    entry_mask = (ind["is_monday_open"] > 0.5) & entry_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    open_arr = df["open"].values
    low_arr = df["low"].values

    entry_positions = np.nonzero(entry_mask.values)[0]

    for pos in entry_positions:
        entries.iloc[pos] = True

        entry_price = open_arr[pos]
        entry_date = day_vals[pos]
        wed_date = entry_date + np.timedelta64(2, "D")

        # Tope estructural: no mantener más allá del cierre del miércoles
        # de la misma semana (día_salida). Se busca la última barra
        # disponible con fecha <= miércoles.
        candidates = np.nonzero(day_vals <= wed_date)[0]
        if candidates.size > 0:
            cap_pos = candidates[-1]
        else:
            cap_pos = pos
        if cap_pos < pos:
            cap_pos = pos

        hold_end_pos = min(pos + int(hold_bars), cap_pos, n - 1)
        if hold_end_pos <= pos:
            hold_end_pos = min(pos + 1, n - 1)

        stop_price = entry_price * (1.0 - stop_pct)

        exit_pos = hold_end_pos
        for j in range(pos + 1, hold_end_pos + 1):
            if low_arr[j] <= stop_price:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits