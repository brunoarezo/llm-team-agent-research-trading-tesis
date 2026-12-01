import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes
    "hora_entrada": (10, 22, "int"),   # hora del dia (0-23), se ajusta a barra 2h mas cercana
    "ma_n": (5, 40, "int"),
    "hold_bars": (4, 20, "int"),
}


def _weekly_ma(df, ma_n):
    return df["close"].rolling(window=ma_n, min_periods=ma_n).mean()


def indicators(df, dia_entrada, hora_entrada, ma_n, hold_bars):
    ma = _weekly_ma(df, ma_n)

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # hora candidata mas cercana (por debajo o igual) dentro de las horas de barra 2h presentes ese dia_entrada
    is_target_day = dow == dia_entrada
    # distancia horaria hacia la hora_entrada objetivo, solo relevante en el dia objetivo
    hour_diff = (hour - hora_entrada).abs()

    out = pd.DataFrame(index=idx)
    out["ma"] = ma
    out["dow"] = dow
    out["hour"] = hour
    out["is_target_day"] = is_target_day
    out["hour_diff"] = hour_diff
    out["close_below_ma"] = df["close"] < ma
    return out


def generate_signals(df, dia_entrada, hora_entrada, ma_n, hold_bars):
    ind = indicators(df, dia_entrada, hora_entrada, ma_n, hold_bars)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_target_day = ind["is_target_day"].to_numpy()
    hour_diff = ind["hour_diff"].to_numpy()
    close_below_ma = ind["close_below_ma"].to_numpy()
    dow = ind["dow"].to_numpy()

    # Para cada dia_entrada dentro del dataset, elegir la barra 2h cuya hora
    # esta mas cerca de hora_entrada (esto evita que un hora_entrada exacto
    # que no coincide con ninguna marca de barra 2h haga que nunca dispare).
    # Se agrupa por (fecha calendario) para encontrar el minimo hour_diff de ese dia.
    dates = df.index.normalize()
    df_idx = pd.DataFrame({
        "date": dates,
        "is_target_day": is_target_day,
        "hour_diff": hour_diff,
        "close_below_ma": close_below_ma,
    }, index=df.index)

    candidate_mask = np.zeros(n, dtype=bool)

    for date_val, group in df_idx[df_idx["is_target_day"]].groupby("date"):
        min_diff = group["hour_diff"].min()
        chosen = group[group["hour_diff"] == min_diff]
        # tomar la primera coincidencia (barra mas temprana con esa distancia minima)
        chosen_pos = chosen.index[0]
        candidate_mask[df.index.get_loc(chosen_pos)] = True

    entry_signal = candidate_mask & close_below_ma

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if entry_signal[i]:
            entries_arr[i] = True
            exit_pos = i + hold_bars
            if exit_pos >= n:
                exit_pos = n - 1
            exits_arr[exit_pos] = True
            i = exit_pos + 1
        else:
            i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits