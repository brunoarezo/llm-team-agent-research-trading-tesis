import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_min": (0.001, 0.02, "float"),
    "pct_cierre": (0.10, 0.60, "float"),
    "hold_bars": (2, 40, "int"),
}


def indicators(df, ret_min, pct_cierre, hold_bars):
    idx = df.index
    dow = idx.dayofweek  # 0=lunes, 4=viernes

    is_friday = pd.Series(dow == 4, index=idx)

    # Identificador de semana (año-semana ISO) para agrupar barras de un mismo viernes
    week_id = pd.Series(idx.isocalendar().week.values, index=idx).astype(int) + \
        pd.Series(idx.isocalendar().year.values, index=idx).astype(int) * 100

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    friday_week_id = week_id.where(is_friday)

    # Apertura de la primera barra del viernes (por semana)
    friday_open_first = open_.where(is_friday).groupby(friday_week_id).transform("first")
    # Cierre de la última barra del viernes (por semana), usando cummax sobre el índice dentro del grupo
    friday_close_running_last = close.where(is_friday).groupby(friday_week_id).cummax() * 0  # placeholder, no usado

    # Cierre "hasta ahora" de la última barra vista del viernes (avanza a medida que llegan barras)
    friday_close_last_seen = close.where(is_friday).groupby(friday_week_id).ffill()
    # High/low acumulados del viernes hasta la barra actual (rango en construcción)
    friday_high_running = high.where(is_friday).groupby(friday_week_id).cummax()
    friday_low_running = low.where(is_friday).groupby(friday_week_id).cummin()

    # Valor final de cada semana de viernes: se toma el último valor observado ese día
    # y se propaga hacia adelante SOLO a partir de ese momento (sin bfill), quedando
    # disponible para las barras del lunes siguiente.
    friday_open_final = friday_open_first.ffill()
    friday_close_final = friday_close_last_seen.ffill()
    friday_high_final = friday_high_running.ffill()
    friday_low_final = friday_low_running.ffill()

    ret_viernes = friday_close_final / friday_open_final - 1.0

    friday_range = (friday_high_final - friday_low_final).replace(0, np.nan)
    pct_cierre_en_rango = (friday_close_final - friday_low_final) / friday_range

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["week_id"] = week_id
    out["is_friday"] = is_friday
    out["ret_viernes"] = ret_viernes
    out["pct_cierre_en_rango"] = pct_cierre_en_rango
    out["friday_high_final"] = friday_high_final
    out["friday_low_final"] = friday_low_final
    return out


def generate_signals(df, ret_min, pct_cierre, hold_bars):
    ind = indicators(df, ret_min, pct_cierre, hold_bars)
    idx = df.index
    n = len(idx)

    dow = ind["dow"].values
    week_id = ind["week_id"].values
    ret_viernes = ind["ret_viernes"].values
    pct_en_rango = ind["pct_cierre_en_rango"].values
    friday_high = ind["friday_high_final"].values
    high = df["high"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Detectar la primera barra de cada semana cuyo día sea distinto del viernes (0-3)
    # y que sea el primer día de negociación de esa semana (primer registro con ese week_id
    # entre los días lunes-jueves).
    is_weekday_pre_friday = (dow >= 0) & (dow <= 3)
    week_change = np.zeros(n, dtype=bool)
    prev_week = None
    for i in range(n):
        w = week_id[i]
        if is_weekday_pre_friday[i]:
            if w != prev_week:
                week_change[i] = True
            prev_week = w
        # si es viernes, no actualizamos prev_week aquí para no confundir con
        # el primer día operativo (el viernes se procesa por separado como fuente
        # del indicador, no como candidato de entrada del "primer día de la semana")

    in_position = False
    bars_in_pos = 0
    entry_friday_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            hit_target = (not np.isnan(entry_friday_high)) and (high[i] > entry_friday_high)
            time_exit = bars_in_pos >= hold_bars
            if hit_target or time_exit:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entry_friday_high = np.nan
            continue

        if week_change[i]:
            rv = ret_viernes[i]
            pr = pct_en_rango[i]
            if not np.isnan(rv) and not np.isnan(pr):
                if (rv < -ret_min) and (pr < pct_cierre):
                    entries[i] = True
                    in_position = True
                    bars_in_pos = 0
                    entry_friday_high = friday_high[i]

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s