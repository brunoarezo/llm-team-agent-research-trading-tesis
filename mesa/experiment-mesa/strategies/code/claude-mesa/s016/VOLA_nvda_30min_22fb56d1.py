import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_open": (1, 2, "int"),
    "f_comp": (0.5, 0.78, "float"),
    "mult_break": (0.18, 0.32, "float"),
    "hold": (2, 6, "int"),
}


def _session_key(df):
    # Jornada de broker = fecha calendario del índice (no se usa la hora de
    # reloj para nada salvo para excluir la barra de las 00:00).
    return df.index.normalize()


def indicators(df, k_open, f_comp, mult_break, hold):
    day_key = _session_key(df)
    pos = df.groupby(day_key).cumcount() + 1  # posición de barra dentro de la jornada, 1-based

    # --- Rango de apertura: max/min de SOLO las primeras k_open barras de
    # cada jornada. No usa nada mas alla de esas k_open barras. ---
    first_k = df.groupby(day_key).apply(
        lambda g: pd.Series(
            {"OR_high": g["high"].iloc[:k_open].max(), "OR_low": g["low"].iloc[:k_open].min()}
        )
    )
    OR_high_full = day_key.map(first_k["OR_high"])
    OR_low_full = day_key.map(first_k["OR_low"])

    # El rango de apertura queda "cerrado" recien cuando se vio la barra
    # k_open; antes de eso no esta definido todavia (evita usar un valor
    # que depende de barras que aun no ocurrieron para esa fila).
    valid_or = pos >= k_open
    OR_high = pd.Series(np.where(valid_or, OR_high_full, np.nan), index=df.index)
    OR_low = pd.Series(np.where(valid_or, OR_low_full, np.nan), index=df.index)
    amp = OR_high - OR_low

    # --- Mediana de amplitud de las ULTIMAS 20 sesiones, estrictamente
    # anteriores a la sesion actual (shift(1) antes del rolling): nunca usa
    # la propia sesion en curso ni sesiones futuras. ---
    day_amp = (first_k["OR_high"] - first_k["OR_low"]).sort_index()
    median_prev20_by_day = day_amp.shift(1).rolling(20, min_periods=20).median()
    median_prev20 = day_key.map(median_prev20_by_day)

    threshold = f_comp * median_prev20
    break_level = OR_high + mult_break * amp

    out = pd.DataFrame(
        {
            "pos": pos.astype(float),
            "OR_high": OR_high,
            "OR_low": OR_low,
            "amp": amp,
            "median_prev20": median_prev20,
            "threshold": threshold,
            "break_level": break_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_open, f_comp, mult_break, hold):
    ind = indicators(df, k_open, f_comp, mult_break, hold)

    day_key = _session_key(df)
    pos = ind["pos"]
    not_midnight = df.index.hour != 0

    compresion_ok = ind["amp"] <= ind["threshold"]
    compresion_ok = compresion_ok.fillna(False)

    candidate = (
        (pos > k_open)
        & (pos <= 7)
        & (df["close"] > ind["break_level"])
        & compresion_ok
        & pd.Series(not_midnight, index=df.index)
    )
    candidate = candidate.fillna(False)

    # Primera barra de quiebre de cada jornada (usa solo datos de la propia
    # jornada hasta la fila actual: cumsum acumulado hacia adelante, nunca
    # hacia atras).
    candidate_cumsum = candidate.groupby(day_key).cumsum()
    first_break = candidate & (candidate_cumsum == 1)

    # Se entra al OPEN de la barra siguiente a la del quiebre: se usa
    # shift(1) (desplazamiento hacia adelante con informacion pasada), nunca
    # shift(-1). La entrada efectiva se ejecuta con datos propios de esa
    # barra (su open), no con datos futuros.
    entries_raw = first_break.shift(1).fillna(False)
    entries = entries_raw & pd.Series(not_midnight, index=df.index)

    # --- Salidas: simulacion secuencial dentro de cada jornada, recorriendo
    # unicamente barras posteriores a la entrada (nunca anteriores ni de
    # otra jornada). ---
    groups_idx = df.groupby(day_key).indices  # dict: dia -> array de posiciones enteras ordenadas
    day_arr = day_key.values
    close_arr = df["close"].to_numpy()
    OR_high_arr = ind["OR_high"].to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for p in entry_positions:
        day_label = day_arr[p]
        day_positions = groups_idx[day_label]
        rel = np.searchsorted(day_positions, p)
        after = day_positions[rel + 1 :]

        if len(after) == 0:
            exits_arr[p] = True
            continue

        or_high_entry = OR_high_arr[p]
        last_day_pos = day_positions[-1]

        exit_q = after[-1]  # fallback (no deberia hacer falta: el ultimo chequeo del loop ya cubre esto)
        for offset, q in enumerate(after, start=1):
            if close_arr[q] < or_high_entry:
                exit_q = q
                break
            if offset == hold:
                exit_q = q
                break
            if q == last_day_pos:
                exit_q = q
                break
        exits_arr[exit_q] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits