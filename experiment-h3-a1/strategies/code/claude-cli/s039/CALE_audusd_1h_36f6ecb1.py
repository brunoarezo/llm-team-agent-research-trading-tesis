import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (20, 26, "int"),   # hora UTC candidata (se usa mod 24, cubre 20:00-02:00 UTC)
    "dias_semana": (1, 5, "int"),      # nº de primeros días hábiles de la semana admitidos (1=solo lunes, 5=toda la semana)
    "n_prev": (2, 10, "int"),          # barras previas para medir debilidad y nivel de referencia de salida
    "hold_bars": (2, 20, "int"),       # barras máximas en posición
}


def indicators(df, hora_entrada, dias_semana, n_prev, hold_bars):
    close = df["close"]
    high = df["high"]

    hour_utc = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # 0=lunes

    # retorno de las últimas n_prev barras cerradas, terminando en la barra actual (ya cerrada)
    ret_prev = close.pct_change(n_prev)

    # máximo de las n_prev barras PREVIAS a la barra actual (excluye la barra actual -> sin look-ahead)
    roll_max_prev = high.shift(1).rolling(window=n_prev, min_periods=n_prev).max()

    hora_objetivo = hora_entrada % 24

    out = pd.DataFrame(index=df.index)
    out["hour_utc"] = hour_utc
    out["dayofweek"] = dow
    out["ret_prev"] = ret_prev
    out["roll_max_prev"] = roll_max_prev
    out["hora_objetivo"] = hora_objetivo
    return out


def generate_signals(df, hora_entrada, dias_semana, n_prev, hold_bars):
    ind = indicators(df, hora_entrada, dias_semana, n_prev, hold_bars)

    hora_objetivo = hora_entrada % 24
    hour_mask = ind["hour_utc"] == hora_objetivo
    day_mask = ind["dayofweek"] < dias_semana          # primeros dias_semana días hábiles (0=lunes)
    weak_mask = ind["ret_prev"] < 0                    # debilidad previa (no impulso)
    valid_level = ind["roll_max_prev"].notna()

    entries_raw = (hour_mask & day_mask & weak_mask & valid_level).fillna(False)

    n = len(df)
    close_vals = df["close"].to_numpy()
    level_vals = ind["roll_max_prev"].to_numpy()
    entries_arr = entries_raw.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    entry_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            hit_target = close_vals[i] > entry_level
            hit_time = bars_in_pos >= hold_bars
            if hit_target or hit_time:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
                entry_level = np.nan
                continue  # no reabrir en la misma barra en que se cierra

        if (not in_position) and entries_arr[i]:
            entries_out[i] = True
            in_position = True
            bars_in_pos = 0
            entry_level = level_vals[i]

    # si queda una posición abierta al final de la serie, se cierra en la última barra
    if in_position:
        exits_out[-1] = True

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits