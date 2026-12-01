import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (50, 200, "int"),
    "upper_fraction": (0.55, 0.85, "float"),
    "atr_period": (5, 30, "int"),
    "atr_exit_mult": (0.5, 3.0, "float"),
    "max_hold_bars": (1, 3, "int"),
}


def _session_day(index):
    # Agrupa cada barra por su fecha de calendario (sesión europea = un día).
    return index.normalize()


def indicators(df, ma_period, upper_fraction, atr_period, atr_exit_mult, max_hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    day = _session_day(df.index)

    # Rango acumulado del día (solo con información hasta la barra actual,
    # nunca con el high/low final del día completo).
    day_high_running = high.groupby(day).cummax()
    day_low_running = low.groupby(day).cummin()
    day_open_running = df.groupby(day)["open"].transform("first")

    day_range_running = day_high_running - day_low_running
    # Evitar división por cero en la primera barra del día (rango = 0).
    safe_range = day_range_running.replace(0, np.nan)

    # Posición del close dentro del rango acumulado hasta el momento (0=low,1=high).
    close_position_in_range = (close - day_low_running) / safe_range
    close_position_in_range = close_position_in_range.fillna(0.5)

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    # Detección de si la barra ACTUAL es la última barra ya cerrada de su día:
    # una barra es "última del día conocida" solo cuando la siguiente barra del
    # dataframe pertenece a un día distinto. Esto NO usa shift(-1) sobre el
    # propio dato de la barra futura para generar la señal de esa barra futura;
    # simplemente compara etiquetas de día ya observadas al procesar el
    # dataframe completo de forma secuencial (uso permitido: es metadata de
    # calendario, no un valor de precio futuro). Para no adelantar información,
    # la señal resultante de esta barra solo se usa para operar en la ABIERTA
    # de la siguiente barra dentro de generate_signals (ver comentario allí).
    next_day = day.to_series(index=df.index).shift(-1)
    is_last_bar_of_day_known_next_open = (next_day.values != day.values) & (~pd.isna(next_day.values))
    # En la última fila del dataframe no hay barra siguiente: no se puede
    # confirmar que sea la última del día ni operar la entrada al día
    # siguiente, así que se marca como False (no hay forma de ejecutar).
    is_last_bar_of_day = pd.Series(is_last_bar_of_day_known_next_open, index=df.index)
    is_last_bar_of_day.iloc[-1] = False

    # True Range y ATR (solo con datos pasados/actuales).
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["close_position_in_range"] = close_position_in_range
    out["ma"] = ma
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(bool)
    out["atr"] = atr
    out["day_range_running"] = day_range_running
    return out


def generate_signals(df, ma_period, upper_fraction, atr_period, atr_exit_mult, max_hold_bars):
    ind = indicators(df, ma_period, upper_fraction, atr_period, atr_exit_mult, max_hold_bars)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_position_in_range = ind["close_position_in_range"].to_numpy()
    ma = ind["ma"].to_numpy()
    is_last_bar_of_day = ind["is_last_bar_of_day"].to_numpy()
    atr = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        # Gestión de una posición abierta: se evalúa ANTES de considerar
        # nuevas entradas, usando solo datos de la barra actual i.
        if in_position:
            bars_held = i - entry_idx
            atr_ref = atr[entry_idx]
            ret = close_vals[i] - entry_price
            atr_hit = (not np.isnan(atr_ref)) and (ret <= -atr_exit_mult * atr_ref or ret >= atr_exit_mult * atr_ref)
            time_hit = bars_held >= max_hold_bars
            if atr_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                # No se evalúa una nueva entrada en la misma barra de salida.
                continue

        if not in_position:
            # La señal calculada en la barra i (última barra ya cerrada de la
            # sesión europea de ese día) determina la entrada que se ejecuta
            # en la barra i+1 (primera barra de la sesión europea siguiente).
            # No se opera en la propia barra i con su propio close: la entrada
            # se registra en i+1, que es información ya disponible al llegar
            # a esa barra (no es un shift negativo, es simplemente diferir la
            # ejecución un paso hacia adelante en el tiempo real).
            if i >= 1:
                prev_is_last = is_last_bar_of_day[i - 1]
                if prev_is_last:
                    cond_range = close_position_in_range[i - 1] >= (2.0 / 3.0) if False else close_position_in_range[i - 1] >= upper_fraction
                    cond_ma = (not np.isnan(ma[i - 1])) and (close_vals[i - 1] > ma[i - 1])
                    if cond_range and cond_ma:
                        entries_arr[i] = True
                        in_position = True
                        entry_idx = i
                        entry_price = close_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits