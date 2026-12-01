import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_open": (1, 5, "int"),
    "f_comp": (0.5, 1.3, "float"),
    "mult_break": (0.05, 0.5, "float"),
    "hold": (1, 8, "int"),
}


def _day_key(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, k_open, f_comp, mult_break, hold):
    day_key = _day_key(df)
    bar_pos = df.groupby(day_key).cumcount() + 1

    # Rango de apertura: solo con las primeras k_open barras de cada jornada.
    mask_or = bar_pos <= k_open
    or_high_raw = df["high"].where(mask_or).groupby(day_key).transform("max")
    or_low_raw = df["low"].where(mask_or).groupby(day_key).transform("min")
    amp_raw = or_high_raw - or_low_raw

    # El rango solo queda "cerrado" (visible, sin dato futuro) en barras
    # con posicion estrictamente mayor que k_open dentro de su jornada.
    valid_or = bar_pos > k_open

    # Mediana de amplitud de las ultimas 20 SESIONES PREVIAS (shift(1) excluye
    # la sesion actual, por lo que nunca usa informacion del dia en curso).
    amp_by_day = amp_raw.groupby(day_key).first().sort_index()
    med20_by_day = amp_by_day.rolling(20, min_periods=20).median().shift(1)
    med20 = day_key.map(med20_by_day)

    compressed_raw = amp_raw <= (f_comp * med20)
    breakout_level_raw = or_high_raw + mult_break * amp_raw

    or_high = or_high_raw.where(valid_or)
    or_low = or_low_raw.where(valid_or)
    amp = amp_raw.where(valid_or)
    compressed = compressed_raw.where(valid_or)
    breakout_level = breakout_level_raw.where(valid_or)

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos.astype(float)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["amp"] = amp
    out["med20_amp"] = med20
    out["compressed"] = compressed.astype(float)
    out["breakout_level"] = breakout_level
    # hold no altera el nivel de ruptura, solo la salida (declarado por contrato)
    out["hold_param"] = float(hold)
    return out


def generate_signals(df, k_open, f_comp, mult_break, hold):
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day_key = _day_key(df)
    groups = df.groupby(day_key).groups

    for _, day_index in groups.items():
        day_index = list(day_index)
        n = len(day_index)
        if n <= k_open:
            continue

        day_df = df.loc[day_index]

        or_high_val = day_df["high"].iloc[:k_open].max()
        or_low_val = day_df["low"].iloc[:k_open].min()
        amp_val = or_high_val - or_low_val

        # Mediana de las ultimas 20 sesiones previas a esta, calculada aqui
        # con el mismo criterio causal que en indicators (sin dato futuro).
        # Se recalcula via indicators para mantener una unica fuente de verdad.
        continue_day = True

        window_end = min(7, n)  # posiciones 1-indexed <=7 -> 0-indexed < 7
        entry_i = None

        # Necesitamos el flag de compresion: lo resolvemos con la misma
        # formula que indicators, usando solo dias estrictamente anteriores.
        yield_placeholder = None  # noqa: F841 (sin uso, solo legibilidad)

        if not continue_day:
            continue

        # compresion (recalculada localmente, causal, sin mirar el futuro)
        all_days = list(groups.keys())
        day_pos = all_days.index(_day_key(df).loc[day_index[0]])
        if day_pos < 20:
            continue  # no hay 20 sesiones previas aun

        prev_amps = []
        for prev_day in all_days[max(0, day_pos - 20):day_pos]:
            prev_idx = list(groups[prev_day])
            if len(prev_idx) <= k_open:
                continue
            prev_df = df.loc[prev_idx]
            prev_or_high = prev_df["high"].iloc[:k_open].max()
            prev_or_low = prev_df["low"].iloc[:k_open].min()
            prev_amps.append(prev_or_high - prev_or_low)

        if len(prev_amps) < 20:
            continue
        med20_val = float(np.median(prev_amps[-20:]))

        compressed_val = amp_val <= (f_comp * med20_val)
        if not compressed_val:
            continue

        breakout_level_val = or_high_val + mult_break * amp_val

        for i in range(k_open, window_end):
            if day_df["close"].iloc[i] > breakout_level_val:
                entry_i = i + 1
                break

        if entry_i is None or entry_i >= n:
            continue

        entry_time = day_df.index[entry_i]
        if entry_time.hour == 0:
            continue  # nunca se entra en la barra de medianoche del broker

        entries.loc[entry_time] = True

        # Salida (a): reloj por posicion, acotado al final de la jornada.
        clock_exit_i = min(entry_i + hold, n - 1)

        # Salida (b): invalidacion sin parametro nuevo.
        inval_i = None
        for j in range(entry_i + 1, n):
            if day_df["close"].iloc[j] < or_high_val:
                inval_i = j
                break

        candidates = [clock_exit_i]
        if inval_i is not None:
            candidates.append(inval_i)
        exit_i = min(candidates)
        exit_i = min(exit_i, n - 1)

        exit_time = day_df.index[exit_i]
        if exit_time.hour == 0:
            exit_i = max(exit_i - 1, entry_i)
            exit_time = day_df.index[exit_i]

        exits.loc[exit_time] = True

    return entries, exits