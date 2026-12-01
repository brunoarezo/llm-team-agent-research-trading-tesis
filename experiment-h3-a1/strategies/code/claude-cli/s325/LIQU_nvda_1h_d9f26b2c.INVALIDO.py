import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.2, 1.5, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "barras_dia": (5, 9, "int"),
    "hold_max": (2, 12, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_caida, mult_rango, atr_n, barras_dia, hold_max):
    idx = df.index
    sess = _session_id(idx)

    # posición de la barra dentro de la sesión (0 = primera barra del día)
    bar_pos = sess.groupby(sess).cumcount()
    bar_pos.index = idx

    # open de la primera barra del día, propagado hacia adelante dentro del día
    day_open = df["open"].where(bar_pos == 0)
    day_open = day_open.groupby(sess.values).ffill()

    # true range de cada barra (usando close previo, sin usar futuro)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR diario: se calcula por día usando SOLO las barras ya cerradas del propio día
    # (promedio expandido de tr dentro de la sesión, hasta la barra actual inclusive,
    # pero desfasado 1 barra para no incluir la barra en curso)
    tr_shifted = tr.shift(1)
    tr_cum_sum = tr_shifted.groupby(sess.values).cumsum()
    tr_cum_count = tr_shifted.groupby(sess.values).cumcount()  # 0,1,2,...
    avg_tr_dia = tr_cum_sum / tr_cum_count.replace(0, np.nan)

    # retorno del día materializado hasta la penúltima barra cerrada:
    # ret_dia en la barra k = close_(k-1) / day_open - 1  (solo tiene sentido en la última barra)
    close_prev_bar = df["close"].shift(1)
    ret_dia = close_prev_bar / day_open - 1

    # media histórica del ATR diario (sobre días anteriores), usando atr_n días previos,
    # calculada solo con el último valor de avg_tr_dia de cada día (el de la penúltima barra)
    # Para evitar lookahead, usamos avg_tr_dia de la barra actual desfasado por sesiones completas.
    daily_last_avg_tr = avg_tr_dia.groupby(sess.values).transform("last")
    day_first_idx = bar_pos == 0
    # serie por día de la última media de rango verdadero de esa sesión
    per_day_val = daily_last_avg_tr[day_first_idx]
    per_day_val.index = sess[day_first_idx].values
    per_day_val = per_day_val.groupby(level=0).first()
    rolling_ref = per_day_val.rolling(atr_n, min_periods=1).mean().shift(1)
    rolling_ref_full = sess.map(rolling_ref)
    rolling_ref_full.index = idx

    # posición dentro de la sesión, usando barras_dia como longitud esperada de sesión
    is_last_bar = bar_pos == (barras_dia - 1)
    is_second_last = bar_pos == (barras_dia - 2)

    out = pd.DataFrame(index=idx)
    out["ret_dia"] = ret_dia
    out["avg_tr_dia"] = avg_tr_dia
    out["rolling_ref_avg_tr"] = rolling_ref_full
    out["bar_pos"] = bar_pos
    out["is_last_bar"] = is_last_bar.astype(int)
    out["is_second_last"] = is_second_last.astype(int)
    out["day_open"] = day_open
    return out


def generate_signals(df, umbral_caida, mult_rango, atr_n, barras_dia, hold_max):
    ind = indicators(df, umbral_caida, mult_rango, atr_n, barras_dia, hold_max)
    idx = df.index

    ret_dia = ind["ret_dia"]
    avg_tr_dia = ind["avg_tr_dia"]
    rolling_ref = ind["rolling_ref_avg_tr"]
    is_last_bar = ind["is_last_bar"].astype(bool)

    cond_caida = ret_dia < -(umbral_caida / 100.0)
    cond_rango_ok = avg_tr_dia <= (mult_rango * rolling_ref)

    entries = is_last_bar & cond_caida & cond_rango_ok & rolling_ref.notna() & ret_dia.notna()
    entries = entries.fillna(False)

    # salida: cierre de la primera barra de la sesión siguiente a cada entrada,
    # o forzada tras hold_max barras si no se ha podido cerrar antes
    exits = pd.Series(False, index=idx)
    entry_positions = np.flatnonzero(entries.values)
    n = len(idx)

    for pos in entry_positions:
        bar_pos_at_entry = int(ind["bar_pos"].iloc[pos])
        # barras restantes hasta el final de la sesión actual (la entrada es la última barra,
        # así que el fin de sesión es pos mismo; la siguiente barra ya es de la sesión siguiente)
        exit_pos = pos + 1
        if exit_pos >= n:
            continue
        # salida deseada: cierre de la primera barra de la sesión siguiente = exit_pos
        # protección hold_max: si excede, forzar cierre en pos + hold_max (o última barra disponible)
        forced_pos = min(pos + hold_max, n - 1)
        final_exit_pos = min(exit_pos, forced_pos)
        exits.iloc[final_exit_pos] = True

    return entries, exits