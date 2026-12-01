import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "barras_espera": (0, 8, "int"),
    "umbral_ret": (0.2, 4.0, "float"),
    "hold_bars": (2, 30, "int"),
    "take_pct": (0.2, 5.0, "float"),
}


def _weekly_context(df):
    """Construye, sin usar información futura, el contexto semanal:
    identificador de semana, posición de la barra dentro de la semana
    y los cierres semanales de las dos semanas anteriores (ya cerradas)."""
    week_id = pd.Series(df.index.to_period("W").asi8, index=df.index)

    # posición (0-based) de cada barra dentro de su semana: solo cuenta
    # barras ya vistas, es puramente causal (cumcount no mira adelante)
    bar_in_week = week_id.groupby(week_id).cumcount()

    # cierre final de cada semana ya transcurrida (agregado por semana:
    # para cualquier barra de la semana i, las semanas i-1 e i-2 están
    # totalmente en el pasado, así que no hay fuga de información)
    weekly_last = df.groupby(week_id)["close"].last()
    weekly_last_prev1 = weekly_last.shift(1)
    weekly_last_prev2 = weekly_last.shift(2)

    close_prev1 = week_id.map(weekly_last_prev1)
    close_prev2 = week_id.map(weekly_last_prev2)

    return week_id, bar_in_week, close_prev1, close_prev2


def indicators(df, barras_espera, umbral_ret, hold_bars, take_pct):
    week_id, bar_in_week, close_prev1, close_prev2 = _weekly_context(df)

    ret_prevweek = close_prev1 / close_prev2 - 1.0
    take_level = close_prev1 * (1.0 + take_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id
    out["bar_in_week"] = bar_in_week
    out["close_prev1"] = close_prev1
    out["close_prev2"] = close_prev2
    out["ret_prevweek"] = ret_prevweek
    out["take_level"] = take_level
    out["hold_bars_param"] = hold_bars
    out["barras_espera_param"] = barras_espera
    return out


def generate_signals(df, barras_espera, umbral_ret, hold_bars, take_pct):
    ind = indicators(df, barras_espera, umbral_ret, hold_bars, take_pct)

    raw_entry = (ind["bar_in_week"] == barras_espera) & (
        ind["ret_prevweek"] < (-umbral_ret / 100.0)
    )
    raw_entry = raw_entry.fillna(False).values

    closes = df["close"].values
    take_level_vals = ind["take_level"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    active_take_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if not np.isnan(active_take_level) and closes[i] > active_take_level:
                exit_now = True
            if bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
                active_take_level = np.nan
        else:
            if raw_entry[i] and not np.isnan(take_level_vals[i]):
                entries[i] = True
                in_position = True
                bars_held = 0
                active_take_level = take_level_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits