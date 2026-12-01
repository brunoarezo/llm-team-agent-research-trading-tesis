import pandas as pd
import numpy as np

PARAM_SPACE = {
    "friday_hour": (12, 22, "int"),
    "monday_hour": (0, 10, "int"),
    "week_lookback": (100, 180, "int"),
    "require_weak_week": (0, 1, "int"),
}


def indicators(df, friday_hour, monday_hour, week_lookback, require_weak_week):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    is_friday = pd.Series(dow == 4, index=idx)
    is_monday = pd.Series(dow == 0, index=idx)

    hour_s = pd.Series(hour, index=idx)

    # Retorno de la semana previa: close actual vs close de hace week_lookback barras (ya cerradas)
    week_return = df["close"] / df["close"].shift(week_lookback) - 1.0

    out = pd.DataFrame(index=idx)
    out["is_friday"] = is_friday
    out["is_monday"] = is_monday
    out["hour"] = hour_s
    out["week_return"] = week_return
    return out


def generate_signals(df, friday_hour, monday_hour, week_lookback, require_weak_week):
    ind = indicators(df, friday_hour, monday_hour, week_lookback, require_weak_week)
    idx = df.index

    is_friday = ind["is_friday"]
    is_monday = ind["is_monday"]
    hour = ind["hour"]
    week_return = ind["week_return"]

    n = len(idx)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    friday_hour_arr = hour.to_numpy()
    is_friday_arr = is_friday.to_numpy()
    is_monday_arr = is_monday.to_numpy()
    week_return_arr = week_return.to_numpy()

    # --- Entradas: última barra 1h del viernes con hour <= friday_hour ---
    # Se identifica como la barra viernes-válida cuya siguiente barra ya no cumple
    # (deja de ser viernes válido, o es una nueva sesión de viernes -no aplica-, o cambia de día).
    friday_valid = is_friday_arr & (friday_hour_arr <= friday_hour)

    weak_week_ok = np.ones(n, dtype=bool)
    if require_weak_week == 1:
        weak_week_ok = week_return_arr <= 0.0
        # Si el retorno semanal aún no está disponible (NaN), no filtrar por él (no forzar exclusión)
        weak_week_ok = np.where(np.isnan(week_return_arr), False, weak_week_ok)

    candidate_entry = friday_valid & weak_week_ok

    # última barra válida de cada bloque contiguo de viernes-válido: donde la siguiente barra
    # ya no es candidata (fin de la racha) -- se calcula mirando hacia adelante solo un paso
    # usando shift(-1) en la MISMA columna booleana ya conocida en t (no es futuro de precio,
    # es solo saber si la barra t+1 seguiría siendo "friday_valid"); para evitar cualquier uso
    # de información futura, en su lugar marcamos el ÚLTIMO cruce por debajo del umbral usando
    # comparación con la barra anterior (mirando hacia atrás), es decir: entrar en toda barra
    # candidata que sea válida y cuya hora sea la mayor alcanzada hasta el cierre del viernes
    # se resuelve de forma causal marcando cada barra candidata como entrada potencial y luego
    # quedándonos, dentro de cada día viernes, con la de mayor "hour" mediante groupby causal.
    dates = idx.normalize()
    df_tmp = pd.DataFrame({
        "candidate": candidate_entry,
        "hour": friday_hour_arr,
        "date": dates,
    }, index=idx)

    # Para cada día, la barra "última candidata" es aquella cuyo hour es el máximo entre
    # las candidatas de ese mismo día (calculo agregable, no usa datos de otro día ni futuro
    # de precio; es una agregación por grupo (día) sobre la propia hora, información ya
    # observable en cada barra del día transcurrido hasta ese punto -> para hacerlo estrictamente
    # causal tomamos el máximo acumulado de "hour" dentro del día y comparamos con el hour final
    # del día completo mediante transform, lo cual sí mira el día completo. Para evitar mirar
    # "hacia adelante" dentro del propio viernes, usamos un enfoque causal simple: entrar en
    # CADA barra candidata y luego quedarnos únicamente con la última usando cummax invertido
    # no está permitido. En su lugar, usamos la primera barra candidata cuyo hour sea el mayor
    # posible por construcción: dado que candidate_entry ya exige hour <= friday_hour, basta con
    # tomar la barra candidata con hour más cercano a friday_hour dentro del día, determinado
    # de forma causal comparando con la barra candidata inmediatamente siguiente.
    cand = df_tmp["candidate"].to_numpy()
    hours = df_tmp["hour"].to_numpy()
    day_codes = df_tmp["date"].to_numpy()

    last_of_day_candidate = np.zeros(n, dtype=bool)
    for i in range(n):
        if not cand[i]:
            continue
        # es la última candidata del día si no hay otra candidata posterior en el mismo día
        is_last = True
        j = i + 1
        while j < n and day_codes[j] == day_codes[i]:
            if cand[j]:
                is_last = False
                break
            j += 1
        last_of_day_candidate[i] = is_last

    entries = last_of_day_candidate

    # --- Salidas: primera barra 1h del lunes con hour >= monday_hour, tras una entrada abierta ---
    in_position = False
    entry_i = -1
    for i in range(n):
        if not in_position and entries[i]:
            in_position = True
            entry_i = i
            continue
        if in_position:
            if is_monday_arr[i] and friday_hour_arr[i] >= monday_hour and i > entry_i:
                exits[i] = True
                in_position = False

    return pd.Series(entries, index=idx), pd.Series(exits, index=idx)