import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (16, 22, "int"),
    "hold_bars": (1, 5, "int"),
    "ret_cap": (0.5, 3.5, "float"),
    "vol_n": (10, 60, "int"),
    "obj_bps": (20, 120, "float"),
}


def indicators(df, hora_entrada, hold_bars, ret_cap, vol_n, obj_bps):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    hour = idx.hour

    week_id = idx.to_period("W-SUN").astype(str)

    close = df["close"]

    # Primer cierre del lunes de cada semana (o el primer dia disponible de esa semana)
    is_monday_first = pd.Series(False, index=idx)
    week_groups = pd.Series(week_id, index=idx)
    first_close_of_week = week_groups.map(
        close.groupby(week_groups).apply(lambda s: s.iloc[0])
    )

    # Retorno acumulado desde el primer cierre de la semana hasta la barra actual
    ret_week_so_far = (close / first_close_of_week) - 1.0

    # Retorno semanal completo: ultimo cierre de cada semana vs primer cierre de esa semana
    last_close_of_week = week_groups.map(
        close.groupby(week_groups).apply(lambda s: s.iloc[-1])
    )
    week_full_ret = (last_close_of_week / first_close_of_week) - 1.0

    # Serie de retornos semanales completos, uno por semana, sin usar informacion futura:
    # construimos la serie indexada por week_id -> retorno final de esa semana (ya cerrada)
    weekly_ret_by_week = week_full_ret.groupby(week_groups).last()
    weekly_ret_by_week = weekly_ret_by_week.sort_index()

    # Para cada barra, la volatilidad de las ultimas vol_n semanas COMPLETAS Y PREVIAS
    # (excluye la semana en curso, para no usar datos futuros de la propia semana)
    weekly_std_series = weekly_ret_by_week.rolling(vol_n, min_periods=max(5, vol_n // 2)).std()
    weekly_std_shifted = weekly_std_series.shift(1)  # solo semanas ya cerradas antes de esta

    vol_n_std_map = weekly_std_shifted.reindex(week_groups.values)
    vol_n_std_map.index = idx

    out = pd.DataFrame(index=idx)
    out["ret_week_so_far"] = ret_week_so_far
    out["week_vol_n_std"] = vol_n_std_map
    out["dow"] = dow
    out["hour"] = hour
    out["ret_cap_threshold"] = ret_cap * vol_n_std_map
    return out


def generate_signals(df, hora_entrada, hold_bars, ret_cap, vol_n, obj_bps):
    ind = indicators(df, hora_entrada, hold_bars, ret_cap, vol_n, obj_bps)
    idx = df.index
    close = df["close"]

    dow = ind["dow"]
    hour = ind["hour"]
    ret_week_so_far = ind["ret_week_so_far"]
    threshold = ind["ret_cap_threshold"]

    is_friday = dow == 4
    is_entry_hour = hour <= hora_entrada

    # Condicion: retorno semanal transcurrido NO extremo al alza
    not_extreme_up = ret_week_so_far < threshold
    not_extreme_up = not_extreme_up.fillna(False)

    # Entrada candidata: viernes, hora <= hora_entrada
    friday_candidates = is_friday & is_entry_hour & not_extreme_up

    week_groups = idx.to_period("W-SUN").astype(str)
    wg = pd.Series(week_groups, index=idx)

    # Ultima barra candidata de cada semana (ultima barra del viernes <= hora_entrada)
    cand_series = pd.Series(friday_candidates.values, index=idx)
    last_friday_bar_mask = pd.Series(False, index=idx)
    for wk, grp_idx in pd.Series(idx, index=idx).groupby(wg).groups.items():
        sub = cand_series.loc[grp_idx]
        true_idx = sub[sub].index
        if len(true_idx) > 0:
            last_friday_bar_mask.loc[true_idx[-1]] = True

    entries = last_friday_bar_mask

    # Salida: hold_bars barras tras la primera barra de la semana siguiente (reapertura),
    # o antes si el retorno desde la entrada supera obj_bps bps
    n = len(idx)
    entry_positions = np.flatnonzero(entries.values)

    exits = pd.Series(False, index=idx)
    obj_ret = obj_bps / 10000.0

    # Para localizar la "primera barra tras la reapertura de la semana siguiente":
    # es la primera barra cuya semana (week_groups) difiere de la semana de entrada.
    week_arr = wg.values

    for pos in entry_positions:
        entry_week = week_arr[pos]
        entry_price = close.iloc[pos]

        # Buscar la primera barra con semana distinta (reapertura)
        reopen_pos = None
        j = pos + 1
        while j < n:
            if week_arr[j] != entry_week:
                reopen_pos = j
                break
            j += 1

        if reopen_pos is None:
            continue

        target_pos = reopen_pos + (hold_bars - 1)
        if target_pos >= n:
            target_pos = n - 1

        # Revisar barra a barra desde reopen_pos hasta target_pos por si se alcanza obj_bps antes
        exit_pos = target_pos
        for k in range(reopen_pos, target_pos + 1):
            ret_k = (close.iloc[k] / entry_price) - 1.0
            if ret_k >= obj_ret:
                exit_pos = k
                break

        exits.iloc[exit_pos] = True

    return entries, exits