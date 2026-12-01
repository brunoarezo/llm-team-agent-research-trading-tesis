import pandas as pd
import numpy as np

PARAM_SPACE = {
    "weak_thr": (0.0005, 0.02, "float"),
    "rng_max": (0.002, 0.03, "float"),
    "entry_hour": (0, 20, "int"),
    "exit_hour": (0, 20, "int"),
    "hold_bars": (1, 12, "int"),
}


def _friday_stats(df):
    """Calcula, de forma causal, el retorno y el rango del último viernes
    completo, disponibles (congelados) a partir del cierre del viernes hasta
    que el siguiente viernes actualiza los valores."""
    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    fri_mask = weekday == 4

    # primer bar del viernes: solo usa el bar actual y el anterior (shift(1),
    # permitido porque mira hacia atrás)
    prev_weekday = weekday.shift(1)
    is_first_friday_bar = fri_mask & (prev_weekday != 4)

    # id de bloque semanal: se incrementa en el primer bar de cada viernes
    friday_block_id = is_first_friday_bar.astype(int).cumsum()

    # open del primer bar del viernes, mantenido constante durante el bloque
    fri_open_marked = df["open"].where(is_first_friday_bar)
    fri_open_running = fri_open_marked.groupby(friday_block_id).ffill()

    # close "corriente" del viernes: su propio close en cada bar del viernes,
    # y se congela con ffill una vez termina el viernes
    fri_close_marked = df["close"].where(fri_mask)
    fri_close_running = fri_close_marked.groupby(friday_block_id).ffill()

    # high/low progresivos del viernes (cummax/cummin son causales: solo usan
    # el pasado y el presente dentro del grupo), congelados después con ffill
    fri_high_masked = df["high"].where(fri_mask)
    fri_low_masked = df["low"].where(fri_mask)

    fri_high_cum = fri_high_masked.groupby(friday_block_id).cummax()
    fri_low_cum = fri_low_masked.groupby(friday_block_id).cummin()

    fri_high_running = fri_high_cum.ffill()
    fri_low_running = fri_low_cum.ffill()

    r_fri = fri_close_running / fri_open_running - 1.0
    rng_fri = (fri_high_running - fri_low_running) / fri_close_running

    return weekday, hour, r_fri, rng_fri


def indicators(df, weak_thr, rng_max, entry_hour, exit_hour, hold_bars):
    weekday, hour, r_fri, rng_fri = _friday_stats(df)

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["hour"] = hour
    out["r_fri"] = r_fri
    out["rng_fri"] = rng_fri
    return out


def generate_signals(df, weak_thr, rng_max, entry_hour, exit_hour, hold_bars):
    entry_hour_i = int(round(entry_hour))
    exit_hour_i = int(round(exit_hour))
    hold_bars_i = max(1, int(round(hold_bars)))

    ind = indicators(df, weak_thr, rng_max, entry_hour, exit_hour, hold_bars)
    weekday = ind["weekday"].to_numpy()
    hour = ind["hour"].to_numpy()
    r_fri = ind["r_fri"]
    rng_fri = ind["rng_fri"]

    is_monday = weekday == 0
    # primera barra de la semana (grid de 4h) cuya hora sea >= entry_hour
    is_entry_slot = (hour >= entry_hour_i) & ((hour - 4) < entry_hour_i)

    weak_friday = (r_fri < -weak_thr).to_numpy()
    quiet_range = (rng_fri < rng_max).to_numpy()

    entry_mask = is_monday & is_entry_slot & weak_friday & quiet_range
    entries = pd.Series(entry_mask, index=df.index).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        max_pos = min(pos + hold_bars_i, n - 1)
        exit_pos = max_pos
        for j in range(pos + 1, max_pos + 1):
            if weekday[j] == 0 and hour[j] == exit_hour_i:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits