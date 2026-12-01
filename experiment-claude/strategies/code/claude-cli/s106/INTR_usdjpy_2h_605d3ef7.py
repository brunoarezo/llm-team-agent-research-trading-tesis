import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.05, 0.40, "float"),
    "entrada_offset": (0, 3, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_pct": (0.10, 1.50, "float"),
    "sl_pct": (0.10, 1.50, "float"),
}


def _friday_return(df):
    """Retorno log entre el cierre de la ultima barra del jueves y el
    cierre de la ultima barra completa del viernes, asignado a esa
    ultima barra del viernes (informacion ya conocida en ese cierre)."""
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    iso_year = idx.isocalendar().year.values
    iso_week = idx.isocalendar().week.values
    week_id = iso_year * 100 + iso_week

    log_close = np.log(df["close"].values)

    is_thursday = dow == 3
    is_friday = dow == 4

    n = len(df)
    thursday_last_close = np.full(n, np.nan)
    friday_last_close = np.full(n, np.nan)
    friday_ret = np.full(n, np.nan)

    # Recorremos por semana (agrupacion natural, sin usar informacion futura
    # dentro de la propia semana: para cada barra usamos solo barras <= ella)
    df_tmp = pd.DataFrame(
        {
            "week_id": week_id,
            "dow": dow,
            "log_close": log_close,
        },
        index=idx,
    )

    for wk, g in df_tmp.groupby("week_id"):
        g_idx = g.index
        # ultimo cierre del jueves de esa semana (si existe), conocido
        # apenas cierra esa barra
        thu_mask = g["dow"].values == 3
        fri_mask = g["dow"].values == 4
        thu_close_val = np.nan
        if thu_mask.any():
            thu_close_val = g.loc[thu_mask, "log_close"].values[-1]
        # para cada barra de viernes en orden, si es la ultima barra
        # completa del viernes hasta el momento, calculamos su retorno
        # respecto al cierre del jueves. Como no sabemos de antemano cual
        # es "la ultima" barra del viernes hasta que la semana avanza,
        # marcamos el retorno en TODAS las barras de viernes usando solo
        # el cierre del jueves (ya conocido) y el propio cierre de esa
        # barra (conocido en ese instante). Luego, al generar señales,
        # solo usaremos el valor de la ULTIMA barra de viernes disponible
        # antes del salto de semana, que se identifica de forma causal
        # comparando con la barra siguiente.
        if fri_mask.any() and not np.isnan(thu_close_val):
            fri_positions = np.where(fri_mask)[0]
            for p in fri_positions:
                friday_ret[df.index.get_loc(g_idx[p])] = (
                    g["log_close"].values[p] - thu_close_val
                )

    return pd.Series(friday_ret, index=idx)


def _week_and_dow(df):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    iso_year = idx.isocalendar().year.values
    iso_week = idx.isocalendar().week.values
    week_id = pd.Series(iso_year * 100 + iso_week, index=idx)
    return week_id, dow


def indicators(df, umbral_ret, entrada_offset, hold_bars, tp_pct, sl_pct):
    friday_ret = _friday_return(df)
    week_id, dow = _week_and_dow(df)

    # ultimo_retorno_viernes_conocido: el retorno de la ultima barra de
    # viernes de la semana anterior, propagado (forward-fill causal) hacia
    # adelante hasta que aparezca uno nuevo. Al usar ffill (no bfill) no se
    # introduce informacion futura: cada barra solo "ve" el ultimo valor de
    # viernes ya cerrado.
    ultimo_retorno_viernes = friday_ret.ffill()

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow.values
    out["week_id"] = week_id.values
    out["friday_ret_raw"] = friday_ret.values
    out["ultimo_retorno_viernes"] = ultimo_retorno_viernes.values
    out["umbral_ret_frac"] = -umbral_ret / 100.0
    out["senal_debilidad"] = (
        ultimo_retorno_viernes.values < (-umbral_ret / 100.0)
    ).astype(float)
    return out


def generate_signals(df, umbral_ret, entrada_offset, hold_bars, tp_pct, sl_pct):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    week_id, dow = _week_and_dow(df)
    friday_ret = _friday_return(df)
    ultimo_retorno_viernes = friday_ret.ffill()

    umbral_frac = -umbral_ret / 100.0
    tp_frac = tp_pct / 100.0
    sl_frac = sl_pct / 100.0

    week_id_arr = week_id.values
    dow_arr = dow.values
    close = df["close"].values

    # Identificar, para cada barra, si es la primera barra de una nueva
    # semana ISO respecto a la barra anterior (transicion de semana),
    # usando solo informacion pasada/actual.
    new_week = np.zeros(n, dtype=bool)
    if n > 0:
        new_week[0] = False  # no hay semana previa conocida completa
        new_week[1:] = week_id_arr[1:] != week_id_arr[:-1]

    # Contador de barra dentro de la semana (0 = primera barra de la semana)
    bar_in_week = np.zeros(n, dtype=int)
    cnt = 0
    for i in range(n):
        if new_week[i]:
            cnt = 0
        bar_in_week[i] = cnt
        cnt += 1

    # senal de debilidad conocida al cierre de la barra anterior (causal):
    # usamos el valor de ultimo_retorno_viernes de la barra INMEDIATAMENTE
    # ANTERIOR a la actual, que ya esta cerrada, para decidir si esta barra
    # es candidata a entrada dentro de la semana nueva.
    ret_prev = ultimo_retorno_viernes.shift(1).values

    in_position = False
    entry_price = 0.0
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            ret_acc = (close[i] - entry_price) / entry_price
            bars_since_entry += 1
            hit_tp = ret_acc >= tp_frac
            hit_sl = ret_acc <= -sl_frac
            hit_time = bars_since_entry >= hold_bars
            if hit_tp or hit_sl or hit_time:
                exits.iloc[i] = True
                in_position = False
            continue

        if new_week[i] and bar_in_week[i] == 0:
            # nos encontramos en el arranque de una semana nueva; buscamos
            # si la barra objetivo (offset) coincide con la posicion actual
            pass

        # condicion de entrada: estamos en la barra "entrada_offset" desde
        # el inicio de la semana, y la debilidad del viernes anterior
        # (conocida antes de esta barra) esta activa.
        if bar_in_week[i] == entrada_offset:
            debil = (
                not np.isnan(ret_prev[i]) and ret_prev[i] < umbral_frac
            )
            if debil:
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                bars_since_entry = 0

    return entries, exits