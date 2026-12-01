import pandas as pd
import numpy as np

# Constante fija (no es parámetro libre): hora de cierre de la última barra
# horaria de la sesión regular (labels de barra = hora de inicio, 9:30-16:00
# ET => última barra horaria comienza a las 15). Se usa solo para forzar el
# cierre de la posición antes del overnight, sin mirar datos futuros: es un
# hecho de calendario conocido de antemano, no información de precio futura.
_LAST_REGULAR_HOUR = 15

PARAM_SPACE = {
    "hora_inicio": (9, 15, "int"),
    "ventana_horas": (1, 4, "int"),
    "umbral_atr": (0.3, 2.0, "float"),
    "atr_len": (10, 50, "int"),
    "hold_bars": (1, 6, "int"),
}


def _compute_core(df, hora_inicio, ventana_horas, umbral_atr, atr_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    day_key = df.index.normalize()
    # Maximo acumulado del dia usando solo barras ya cerradas (shift dentro
    # del propio dia, evita arrastrar el maximo del dia anterior).
    day_cummax = high.groupby(day_key).cummax()
    running_max_prev = day_cummax.groupby(day_key).shift(1)

    pullback_price = running_max_prev - close
    pullback_atr = pullback_price / atr

    rng = (high - low).replace(0.0, np.nan)
    rejection_level = low + 0.25 * rng
    rejection_margin = close - rejection_level

    hour = pd.Series(df.index.hour, index=df.index)
    in_window = (hour >= hora_inicio) & (hour < hora_inicio + ventana_horas)

    is_forced_exit_bar = hour == _LAST_REGULAR_HOUR

    return {
        "atr": atr,
        "running_max_prev": running_max_prev,
        "pullback_atr": pullback_atr,
        "rejection_margin": rejection_margin,
        "in_window": in_window,
        "is_forced_exit_bar": is_forced_exit_bar,
        "hour": hour,
    }


def indicators(df, hora_inicio, ventana_horas, umbral_atr, atr_len, hold_bars):
    core = _compute_core(df, hora_inicio, ventana_horas, umbral_atr, atr_len, hold_bars)

    out = pd.DataFrame(index=df.index)
    out["atr"] = core["atr"]
    out["running_max_prev"] = core["running_max_prev"]
    out["pullback_atr"] = core["pullback_atr"]
    out["rejection_margin"] = core["rejection_margin"]
    out["in_window"] = core["in_window"].astype(float)
    out["is_forced_exit_bar"] = core["is_forced_exit_bar"].astype(float)
    return out


def generate_signals(df, hora_inicio, ventana_horas, umbral_atr, atr_len, hold_bars):
    core = _compute_core(df, hora_inicio, ventana_horas, umbral_atr, atr_len, hold_bars)

    pullback_atr = core["pullback_atr"]
    rejection_margin = core["rejection_margin"]
    in_window = core["in_window"]
    is_forced_exit_bar = core["is_forced_exit_bar"]
    running_max_prev = core["running_max_prev"]
    close = df["close"]

    valid = pullback_atr.notna() & rejection_margin.notna()
    # Senal evaluada con la barra ya cerrada: desplazamiento suficiente desde
    # el maximo del dia y cierre fuera del tercio inferior de su propio rango.
    signal_raw = valid & in_window & (pullback_atr >= umbral_atr) & (rejection_margin > 0.0)

    n = len(df)
    signal_arr = signal_raw.to_numpy()
    forced_arr = is_forced_exit_bar.to_numpy()
    close_arr = close.to_numpy()
    run_max_arr = running_max_prev.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    pos_open = False
    entry_running_max = np.nan
    bars_in_pos = 0

    for i in range(n):
        if not pos_open:
            if signal_arr[i] and (i + 1) < n:
                entries[i + 1] = True
                pos_open = True
                entry_running_max = run_max_arr[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            recovered = (not np.isnan(entry_running_max)) and (close_arr[i] > entry_running_max)
            held_enough = bars_in_pos >= hold_bars
            forced = bool(forced_arr[i])
            if recovered or held_enough or forced:
                exits[i] = True
                pos_open = False
                entry_running_max = np.nan
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits