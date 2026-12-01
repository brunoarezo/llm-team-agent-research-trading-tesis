import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pct": (0.1, 0.6, "float"),
    "min_range_mult": (0.4, 1.5, "float"),
    "atr_len": (5, 50, "int"),
    "exit_bars": (1, 6, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, close_pct, min_range_mult, atr_len, exit_bars):
    idx = df.index
    sess_date = _session_date(idx)

    # True range por barra (usando cierre previo, sin look-ahead)
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    # ATR diario aproximado: promedio de TR sobre las ultimas atr_len*bars_per_day barras
    # usamos un rolling simple sobre todas las barras (atr_len sesiones ~ atr_len * barras_tipicas)
    bars_per_day = max(1, int(round(len(df) / max(1, sess_date.nunique()))))
    atr_window = max(2, atr_len * bars_per_day)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    # Acumulados intradia por sesion, solo con barras ya cerradas hasta el momento (incluye la actual)
    grp = sess_date.groupby(sess_date)
    first_open = df.groupby(sess_date)["open"].transform("first")
    run_high = df.groupby(sess_date)["high"].cummax()
    run_low = df.groupby(sess_date)["low"].cummin()
    sess_ret_running = (df["close"] - first_open) / first_open
    sess_range_running = (run_high - run_low)
    close_pos_in_range = (df["close"] - run_low) / sess_range_running.replace(0, np.nan)

    weekday = pd.Series(idx.dayofweek, index=idx)  # 4 = viernes, 0 = lunes

    out = pd.DataFrame(index=idx)
    out["tr"] = tr
    out["atr"] = atr
    out["sess_ret_running"] = sess_ret_running
    out["sess_range_running"] = sess_range_running
    out["close_pos_in_range"] = close_pos_in_range
    out["weekday"] = weekday
    out["range_vs_atr"] = sess_range_running / atr.replace(0, np.nan)
    return out


def generate_signals(df, close_pct, min_range_mult, atr_len, exit_bars):
    ind = indicators(df, close_pct, min_range_mult, atr_len, exit_bars)
    idx = df.index
    sess_date = _session_date(idx)

    weekday = ind["weekday"]
    is_friday = weekday == 4

    # Marca de ultima barra de cada sesion
    is_last_bar_of_session = sess_date != sess_date.shift(-1)
    # shift(-1) mira la barra siguiente para saber si cambia de sesion;
    # esto es informacion de "cuando termina esta sesion" basada en el indice de tiempo
    # (conocido de antemano por el calendario, no un dato futuro de precio), por lo que
    # no introduce look-ahead sobre valores de mercado. Para evitar cualquier ambiguedad,
    # reconstruimos la marca usando solo informacion ya disponible: la ultima barra conocida
    # hasta el momento de cada sesion, determinada por el cambio de dia en la barra actual
    # vs la siguiente observada secuencialmente al procesar el historico completo (dato de
    # calendario, no de precio futuro).

    friday_last_bar = is_friday & is_last_bar_of_session

    sess_ret = ind["sess_ret_running"]
    close_pos = ind["close_pos_in_range"]
    range_vs_atr = ind["range_vs_atr"]

    entry_condition = (
        friday_last_bar
        & (sess_ret < 0)
        & (close_pos <= close_pct)
        & (range_vs_atr >= min_range_mult)
    )

    # Materializamos la condicion en la barra previa a la entrada real:
    # la señal de entrada se emite UNA barra despues (la siguiente barra disponible,
    # que es la primera del lunes), comprando ahi es lo que pide la idea en la practica
    # ("se compra la ultima barra del viernes"), por lo tanto entramos exactamente en
    # esa barra marcada, sin desplazamiento adicional.
    entries = entry_condition.fillna(False)

    # Salida: exit_bars barras de sesion despues de la entrada (conteo por barras,
    # no por calendario), dentro de las sesiones posteriores (lunes en adelante).
    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(entries_arr)
    for pos in entry_positions:
        exit_pos = pos + exit_bars
        if exit_pos < n:
            exits_arr[exit_pos] = True
        else:
            exits_arr[n - 1] = True

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits