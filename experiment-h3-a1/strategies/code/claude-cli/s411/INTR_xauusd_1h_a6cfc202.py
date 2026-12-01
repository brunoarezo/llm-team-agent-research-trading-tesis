import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ancla": (10, 22, "int"),
    "ret_min": (0.0005, 0.012, "float"),
    "pos_min": (0.5, 0.97, "float"),
    "hold_bars": (2, 16, "int"),
}


def indicators(df, hora_ancla, ret_min, pos_min, hold_bars):
    idx = df.index
    day = pd.Series(idx.date, index=idx)

    open_, high, low, close = df["open"], df["high"], df["low"], df["close"]

    # Precio de apertura del día (primera barra del día)
    day_open = close.groupby(day).transform(lambda s: open_.loc[s.index].iloc[0])
    day_open = open_.groupby(day).transform("first")

    # Máximo/mínimo del día usando solo barras ya cerradas hasta la actual (expanding)
    day_group = high.groupby(day)
    day_max_so_far = day_group.cummax()
    day_group_low = low.groupby(day)
    day_min_so_far = day_group_low.cummin()

    ret_dia = close / day_open - 1.0

    rango = (day_max_so_far - day_min_so_far)
    pos = (close - day_min_so_far) / rango.replace(0, np.nan)
    pos = pos.fillna(0.0)

    hora = pd.Series(idx.hour, index=idx)
    es_hora_ancla = (hora == hora_ancla)

    out = pd.DataFrame(
        {
            "ret_dia": ret_dia,
            "pos": pos,
            "es_hora_ancla": es_hora_ancla.astype(float),
            "day_open": day_open,
            "day_max_so_far": day_max_so_far,
            "day_min_so_far": day_min_so_far,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_ancla, ret_min, pos_min, hold_bars):
    ind = indicators(df, hora_ancla, ret_min, pos_min, hold_bars)

    cond_entrada = (
        (ind["es_hora_ancla"] > 0.5)
        & (ind["ret_dia"] >= ret_min)
        & (ind["pos"] >= pos_min)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low_vals = df["low"].values
    entry_idx_positions = np.where(cond_entrada.values)[0]

    # Evitar solapamiento: una vez dentro, no volver a entrar hasta salir
    in_position_until = -1
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    for pos_i in entry_idx_positions:
        if pos_i <= in_position_until:
            continue
        final_entries[pos_i] = True
        entry_low = low_vals[pos_i]
        exit_target = min(pos_i + hold_bars, n - 1)

        exit_pos = exit_target
        for j in range(pos_i + 1, exit_target + 1):
            if low_vals[j] < entry_low:
                exit_pos = j
                break

        final_exits[exit_pos] = True
        in_position_until = exit_pos

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)

    return entries, exits