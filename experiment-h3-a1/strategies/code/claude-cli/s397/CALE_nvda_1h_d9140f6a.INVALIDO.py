import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_debil": (0.0, 3.0, "float"),
    "hold_dias": (1, 8, "int"),
    "take_pct": (1.0, 8.0, "float"),
}


def _session_features(df):
    """Calcula, sin usar información futura, las series intermedias por sesión:
    día calendario de cada barra, posición dentro de la sesión, cierre/alto/bajo
    acumulados de la sesión y el cierre de la barra anterior dentro del mismo día.
    """
    date_key = pd.Series(df.index.date, index=df.index)
    grp = df.groupby(date_key)

    first_close = grp["close"].transform("first")
    day_high = grp["high"].transform("max")
    day_low = grp["low"].transform("min")
    bar_count = grp["close"].transform("count")
    bar_rank = grp.cumcount()
    prev_close = grp["close"].shift(1)

    is_last_bar = bar_rank == (bar_count - 1)
    weekday = pd.Series(df.index.weekday, index=df.index)

    day_range = (day_high - day_low).replace(0.0, np.nan)
    close_pos_pct = (df["close"] - day_low) / day_range

    ret_to_penultimate = (prev_close - first_close) / first_close * 100.0

    return date_key, is_last_bar, weekday, close_pos_pct, ret_to_penultimate


def indicators(df, umbral_debil, hold_dias, take_pct):
    date_key, is_last_bar, weekday, close_pos_pct, ret_to_penultimate = _session_features(df)

    out = pd.DataFrame(index=df.index)
    out["ret_sesion_a_penultima_pct"] = ret_to_penultimate
    out["close_pos_en_rango_pct"] = close_pos_pct
    out["weekday"] = weekday
    out["is_ultima_barra_sesion"] = is_last_bar.astype(float)
    out["umbral_debil_param"] = float(umbral_debil)
    out["hold_dias_param"] = float(hold_dias)
    out["take_pct_param"] = float(take_pct)
    return out


def generate_signals(df, umbral_debil, hold_dias, take_pct):
    date_key, is_last_bar, weekday, close_pos_pct, ret_to_penultimate = _session_features(df)

    is_tuesday = weekday == 1
    entries = (
        is_last_bar
        & is_tuesday
        & (ret_to_penultimate < -umbral_debil)
        & (close_pos_pct <= (1.0 / 3.0))
    )
    entries = entries.fillna(False)

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    if n == 0:
        return entries, pd.Series(exits_arr, index=df.index)

    # Día de trading secuencial (0,1,2,...) por fecha, en orden de aparición.
    day_codes, _ = pd.factorize(date_key.to_numpy(), sort=False)

    is_last_arr = is_last_bar.to_numpy()
    last_bar_positions = {}
    for i in range(n):
        if is_last_arr[i]:
            last_bar_positions[int(day_codes[i])] = i

    closes = df["close"].to_numpy()
    entries_arr = entries.to_numpy()
    entry_positions = np.where(entries_arr)[0]

    for pos in entry_positions:
        entry_day = int(day_codes[pos])
        target_day = entry_day + int(hold_dias)
        target_pos = last_bar_positions.get(target_day, n - 1)
        if target_pos < pos:
            target_pos = n - 1

        entry_price = closes[pos]
        exit_pos = target_pos
        for j in range(pos + 1, target_pos + 1):
            ret = (closes[j] - entry_price) / entry_price * 100.0
            if ret > take_pct:
                exit_pos = j
                break

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits