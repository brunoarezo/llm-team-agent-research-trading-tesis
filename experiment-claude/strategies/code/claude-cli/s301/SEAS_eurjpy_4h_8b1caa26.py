import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),       # 0=lunes ... 4=viernes (día de la semana objetivo)
    "n_barras_previas": (2, 12, "int"),  # barras 4h usadas para medir el retorno previo (0.5 a 2 días)
    "sl_atr": (0.5, 5.0, "float"),       # múltiplo de ATR para el stop loss
    "atr_n": (5, 30, "int"),             # periodo del ATR
}


def _building_blocks(df, n_barras_previas, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True Range / ATR — solo usa la barra actual y barras pasadas.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Retorno de las n_barras_previas barras YA CERRADAS antes de la barra actual.
    ret_prev = close.shift(1) / close.shift(1 + n_barras_previas) - 1.0

    # Día de la semana de la barra actual (0=lunes..4=viernes, 5/6=fin de semana si los hay).
    dow = pd.Series(df.index.dayofweek, index=df.index, dtype=float)

    # Fecha calendario de la barra actual y de la barra ANTERIOR (comparación hacia atrás, segura).
    date_codes = pd.Series(df.index.date, index=df.index)
    prev_date_codes = date_codes.shift(1)
    is_new_day = (date_codes != prev_date_codes).astype(float)  # primera barra del día = 1.0

    prev_dow = dow.shift(1)

    return atr, ret_prev, dow, is_new_day, prev_dow


def indicators(df, dia_objetivo, n_barras_previas, sl_atr, atr_n):
    atr, ret_prev, dow, is_new_day, prev_dow = _building_blocks(df, n_barras_previas, atr_n)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_prev_n"] = ret_prev
    out["dow"] = dow
    out["is_new_day"] = is_new_day
    out["prev_dow"] = prev_dow
    # marca informativa (continua, no la señal final) del día objetivo configurado
    out["dia_objetivo"] = float(dia_objetivo)
    out["sl_atr_mult"] = float(sl_atr)
    return out


def generate_signals(df, dia_objetivo, n_barras_previas, sl_atr, atr_n):
    atr, ret_prev, dow, is_new_day, prev_dow = _building_blocks(df, n_barras_previas, atr_n)

    close_arr = df["close"].to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)
    ret_prev_arr = ret_prev.to_numpy(dtype=float)
    dow_arr = dow.to_numpy(dtype=float)
    prev_dow_arr = prev_dow.to_numpy(dtype=float)
    is_new_day_arr = is_new_day.to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    # Recorrido estrictamente secuencial: en cada paso i solo se usan valores
    # de índices <= i (todos ya construidos con shift() hacia atrás), nunca
    # información de barras futuras.
    for i in range(n):
        if in_position:
            atr_val = atr_arr[i]
            stop_hit = False
            if not np.isnan(atr_val) and entry_price > 0:
                current_ret = close_arr[i] / entry_price - 1.0
                atr_frac = atr_val / entry_price
                if current_ret < -sl_atr * atr_frac:
                    stop_hit = True

            day_ended = bool(is_new_day_arr[i]) and (prev_dow_arr[i] == dia_objetivo)

            if stop_hit or day_ended:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                continue

        if not in_position:
            is_start_of_target_day = bool(is_new_day_arr[i]) and (dow_arr[i] == dia_objetivo)
            r = ret_prev_arr[i]
            if is_start_of_target_day and not np.isnan(r) and r < 0:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits