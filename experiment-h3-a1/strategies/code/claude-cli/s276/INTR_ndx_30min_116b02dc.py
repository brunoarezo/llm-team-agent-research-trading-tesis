import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: prima de calendario intradía en ndx.
# En el tramo final de la sesión (medido como horas transcurridas desde la
# apertura de la sesión, no como hora de reloj fija, para no depender de la
# frecuencia del índice) se compra si el índice acumula una caída relevante
# desde la apertura del día hasta la última barra ya cerrada. Se sostiene la
# posición un número fijo de barras (cubriendo cierre + apertura siguiente)
# o se cierra antes si el retorno desde la entrada supera un objetivo.
#
# Todo el cálculo evita `shift` sobre el DatetimeIndex (o `shift(freq=...)`),
# que es lo que producía el NullFrequencyError cuando el índice de 30min no
# tiene una frecuencia regular (huecos por fin de semana / festivos). En su
# lugar se usa `Series.shift(n)` puramente posicional (sin freq) y
# `groupby(...).transform(...)` para los agregados por día.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "umbral_caida": (0.003, 0.02, "float"),   # caída mínima acumulada intradía exigida
    "horas_entrada": (4.0, 6.5, "float"),      # horas desde la apertura de la sesión am.
    "hold_bars": (1, 8, "int"),                # barras de 30min que se mantiene la posición
    "take_r": (0.002, 0.02, "float"),          # take profit relativo desde la entrada
}


def _session_building_blocks(df):
    """Agregados por día de sesión, todos calculados de forma causal
    (solo con información de la propia fila y de la primera barra del
    día, que siempre es anterior o igual en el tiempo)."""
    day_key = pd.Series(df.index.date, index=df.index)

    session_open_price = df.groupby(day_key)["open"].transform("first")

    ts = pd.Series(df.index, index=df.index)
    session_open_ts = ts.groupby(day_key).transform("first")
    elapsed_hours = (ts - session_open_ts) / pd.Timedelta(hours=1)

    # última barra CERRADA anterior a la actual (shift posicional, sin freq)
    prev_close = df["close"].shift(1)
    prev_day_key = day_key.shift(1)
    same_day_prev = prev_day_key == day_key
    prev_close_same_day = prev_close.where(same_day_prev)

    return day_key, session_open_price, elapsed_hours, prev_close_same_day


def indicators(df, umbral_caida, horas_entrada, hold_bars, take_r):
    day_key, session_open_price, elapsed_hours, prev_close_same_day = _session_building_blocks(df)

    r_dia = prev_close_same_day / session_open_price - 1.0

    # bar de entrada = primera barra del día en cruzar el umbral horario
    reached = elapsed_hours >= horas_entrada
    reached_prev = reached.shift(1).fillna(False)
    entry_window = reached & (~reached_prev)

    weak_day = r_dia < -umbral_caida

    entry_signal = (entry_window & weak_day).astype(float)

    out = pd.DataFrame(index=df.index)
    out["session_open_price"] = session_open_price
    out["elapsed_hours"] = elapsed_hours.astype(float)
    out["prev_close_same_day"] = prev_close_same_day
    out["r_dia"] = r_dia
    out["entry_window"] = entry_window.astype(float)
    out["weak_day"] = weak_day.astype(float)
    out["entry_signal"] = entry_signal
    out["hold_bars_param"] = float(hold_bars)
    out["take_r_param"] = float(take_r)
    return out


def generate_signals(df, umbral_caida, horas_entrada, hold_bars, take_r):
    ind = indicators(df, umbral_caida, horas_entrada, hold_bars, take_r)

    entries = (ind["entry_signal"] > 0.5).reindex(df.index).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_pos = -1

    entries_arr = entries.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_pos
            ret = close[i] / entry_price - 1.0
            hit_take = ret >= take_r
            hit_time = bars_held >= hold_bars
            if hit_take or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_pos = -1
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            entry_pos = i

    if in_position and entry_pos >= 0:
        exits.iloc[n - 1] = True

    return entries, exits