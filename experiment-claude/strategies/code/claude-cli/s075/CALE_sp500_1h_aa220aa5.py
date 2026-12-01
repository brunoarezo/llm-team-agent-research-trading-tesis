import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 1, "int"),
    "entry_hour": (8, 15, "int"),
    "max_prev_week_ret": (0.5, 5.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def _weekly_return_asof(df):
    """
    Retorno de la semana calendario previa COMPLETA, calculado sin usar
    información futura: para cada barra se identifica el último cierre
    de viernes disponible antes del inicio de la semana en curso, y el
    cierre de viernes anterior a ese. El valor queda disponible recién en
    la barra en la que efectivamente se conoce (después de que el viernes
    correspondiente ya cerró), evitando cualquier fuga hacia adelante.
    """
    idx = df.index
    dow = idx.dayofweek
    iso_year = idx.isocalendar().year.values
    iso_week = idx.isocalendar().week.values
    week_key = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)

    close = df["close"].values
    n = len(df)

    # Último close visto hasta el momento por cada week_key (se va actualizando
    # barra a barra, solo con datos ya materializados hasta esa barra).
    last_close_this_week = np.full(n, np.nan)
    # Diccionario: mapea week_key -> último close de viernes cerrado de esa semana
    friday_close_by_week = {}
    # Orden ascendente de las claves de semana para poder ubicar la "semana anterior"
    week_keys_seen = []

    is_friday = dow == 4

    result = np.full(n, np.nan)

    current_week_friday_close = {}  # week_key -> close de viernes ya confirmado
    week_order = []  # lista ordenada de week_keys con viernes confirmado

    for i in range(n):
        wk = week_key[i]

        # Buscar el retorno de la semana previa completa usando SOLO
        # viernes ya confirmados antes de la barra actual.
        if wk not in current_week_friday_close and week_order:
            # la semana actual (wk) aún no tiene viernes propio confirmado;
            # tomamos las dos últimas semanas con viernes confirmado y ya
            # materializado antes de esta barra.
            if len(week_order) >= 2:
                w_prev1 = week_order[-1]
                w_prev2 = week_order[-2]
                c1 = current_week_friday_close[w_prev1]
                c2 = current_week_friday_close[w_prev2]
                if c2 != 0:
                    result[i] = (c1 / c2 - 1.0) * 100.0
        elif wk in current_week_friday_close and len(week_order) >= 3:
            # Estamos dentro de la misma semana de un viernes ya confirmado
            # (caso raro, p.ej. barras posteriores al viernes en la misma
            # semana calendario); usamos las dos semanas anteriores a esa.
            pos = week_order.index(wk)
            if pos >= 2:
                w_prev1 = week_order[pos - 1]
                w_prev2 = week_order[pos - 2]
                c1 = current_week_friday_close[w_prev1]
                c2 = current_week_friday_close[w_prev2]
                if c2 != 0:
                    result[i] = (c1 / c2 - 1.0) * 100.0

        # Después de usar la información disponible hasta ANTES de esta barra,
        # si esta barra es viernes, confirmamos su close como cierre de esa
        # semana (queda disponible recién para barras FUTURAS).
        if is_friday[i]:
            current_week_friday_close[wk] = close[i]
            if wk not in week_order:
                week_order.append(wk)

    return pd.Series(result, index=idx)


def indicators(df, entry_dow, entry_hour, max_prev_week_ret, hold_bars):
    prev_week_ret = _weekly_return_asof(df)

    out = pd.DataFrame(index=df.index)
    out["prev_week_return_pct"] = prev_week_ret
    out["dow"] = df.index.dayofweek.astype(float)
    out["hour"] = df.index.hour.astype(float)
    return out


def generate_signals(df, entry_dow, entry_hour, max_prev_week_ret, hold_bars):
    ind = indicators(df, entry_dow, entry_hour, max_prev_week_ret, hold_bars)

    dow = df.index.dayofweek
    hour = df.index.hour

    is_entry_slot = (dow == entry_dow) & (hour == entry_hour)
    prev_week_ok = ind["prev_week_return_pct"] <= max_prev_week_ret

    entries = is_entry_slot & prev_week_ok.fillna(False)
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    entries = pd.Series(entries.values, index=df.index)

    return entries, exits