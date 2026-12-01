import pandas as pd
import numpy as np

PARAM_SPACE = {
    "frac_q": (0.1, 0.6, "float"),
    "w_sess": (2, 8, "int"),
    "t_atr": (0.3, 2.0, "float"),
    "hold_mult": (1, 2, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, frac_q, w_sess, t_atr, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    hour = df.index.hour

    # --- ATR(30), solo con informacion pasada (shift(1) sobre el close previo) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(30, min_periods=30).mean()

    # --- agregados por sesion de broker (dia), solo de los bloques hora 8 y hora 12 ---
    sess = _session_date(df.index)
    is_h8 = hour == 8
    is_h12 = hour == 12

    h8_high = high.where(is_h8)
    h8_low = low.where(is_h8)
    h12_high = high.where(is_h12)
    h12_low = low.where(is_h12)

    day_h8_high = h8_high.groupby(sess).max()
    day_h8_low = h8_low.groupby(sess).min()
    day_h12_high = h12_high.groupby(sess).max()
    day_h12_low = h12_low.groupby(sess).min()

    day_max = pd.concat([day_h8_high, day_h12_high], axis=1).max(axis=1)
    day_min = pd.concat([day_h8_low, day_h12_low], axis=1).min(axis=1)

    # Rango de las w_sess sesiones YA CERRADAS: ventana movil desplazada un dia
    # (excluye por completo la sesion en curso).
    prior_max = day_max.rolling(w_sess, min_periods=w_sess).max().shift(1)
    prior_min = day_min.rolling(w_sess, min_periods=w_sess).min().shift(1)

    # Se agrega el bloque de hora 8 de la sesion EN CURSO, que a la hora del
    # bloque de hora 12 ya esta cerrado (precede cronologicamente dentro del
    # mismo dia). El bloque de hora 12 en curso (la propia barra de entrada)
    # nunca se incluye en el rango.
    eu_max_day = pd.concat([prior_max, day_h8_high], axis=1).max(axis=1)
    eu_min_day = pd.concat([prior_min, day_h8_low], axis=1).min(axis=1)

    eu_max_bar = sess.map(eu_max_day)
    eu_min_bar = sess.map(eu_min_day)

    # Solo tiene sentido (y solo se usa) en el bloque de hora 12: en ese
    # instante el bloque de hora 8 de la misma sesion ya cerro. Para el resto
    # de los bloques se anula para no exponer un valor que todavia incorpora
    # informacion del propio dia que esas barras aun no vivieron.
    only_h12 = pd.Series(np.where(is_h12, 1.0, np.nan), index=df.index)
    eu_max = eu_max_bar * only_h12
    eu_min = eu_min_bar * only_h12

    range_width = eu_max - eu_min
    threshold = eu_min + frac_q * range_width

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["eu_max"] = eu_max
    out["eu_min"] = eu_min
    out["range_width"] = range_width
    out["threshold"] = threshold
    return out


def generate_signals(df, frac_q, w_sess, t_atr, hold_mult):
    ind = indicators(df, frac_q, w_sess, t_atr, hold_mult)

    hour = df.index.hour.to_numpy()
    close = df["close"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)
    threshold = ind["threshold"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    max_hold_bars = int(hold_mult) * 2  # tope: nunca mas de 4 bloques de 4h

    in_position = False
    pending_exit = False
    entry_price = np.nan
    entry_i = -1

    for i in range(n):
        h = hour[i]

        if in_position:
            if pending_exit:
                if h == 0:
                    # barra no operable: se posterga la salida al cierre
                    # del bloque de 04:00
                    continue
                exits[i] = True
                in_position = False
                pending_exit = False
                continue

            a = atr[i]
            target_hit = (not np.isnan(a)) and close[i] >= entry_price + t_atr * a
            stop_hit = (not np.isnan(a)) and close[i] <= entry_price - 0.9 * a
            bars_held = i - entry_i
            time_hit = bars_held >= max_hold_bars

            if target_hit or stop_hit or time_hit:
                if h == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
        else:
            th = threshold[i]
            if h == 12 and not np.isnan(th) and close[i] <= th:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_i = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits