import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),     # 0=lunes ... 4=viernes
    "hora_entrada": (0, 10, "int"),   # indice sobre las horas disponibles en la serie
    "ret_win": (3, 20, "int"),        # barras cerradas para medir el retorno previo
    "hold_bars": (2, 20, "int"),      # barras de permanencia maxima
    "tp_pct": (0.001, 0.02, "float"), # take profit fijo (fraccion, ej. 0.005 = 0.5%)
}


def _hour_target(df, hora_entrada):
    # Mapea hora_entrada (indice) a una hora realmente presente en los datos,
    # para que el parametro nunca apunte a una hora que no existe en la serie.
    unique_hours = np.sort(pd.unique(df.index.hour))
    if len(unique_hours) == 0:
        return 0
    return unique_hours[hora_entrada % len(unique_hours)]


def _entry_condition(df, dia_entrada, hora_entrada, ret_win):
    close = df["close"]
    hour_target = _hour_target(df, hora_entrada)

    # Retorno acumulado de las ultimas ret_win barras CERRADAS anteriores a la
    # entrada: usa shift(1) para excluir la barra actual y shift(1+ret_win)
    # para el punto de partida. No usa nada posterior a la barra actual.
    cum_ret_prior = close.shift(1) / close.shift(1 + ret_win) - 1

    dow = df.index.dayofweek
    hour = df.index.hour

    day_match = dow == dia_entrada
    hour_match = hour == hour_target
    flow_down = cum_ret_prior < 0

    cond = pd.Series(day_match & hour_match, index=df.index) & flow_down.fillna(False)
    return cond, cum_ret_prior, hour_target


def indicators(df, dia_entrada, hora_entrada, ret_win, hold_bars, tp_pct):
    cond, cum_ret_prior, hour_target = _entry_condition(df, dia_entrada, hora_entrada, ret_win)

    out = pd.DataFrame(index=df.index)
    out["cum_ret_prior"] = cum_ret_prior
    out["day_match"] = (df.index.dayofweek == dia_entrada).astype(float)
    out["hour_match"] = (df.index.hour == hour_target).astype(float)
    out["entry_condition"] = cond.astype(float)
    return out


def generate_signals(df, dia_entrada, hora_entrada, ret_win, hold_bars, tp_pct):
    close = df["close"]
    n = len(df)

    cond_entry, _, _ = _entry_condition(df, dia_entrada, hora_entrada, ret_win)
    cond_entry_vals = cond_entry.to_numpy()
    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    pos_open = False
    entry_price = np.nan
    entry_pos = -1

    for i in range(n):
        if not pos_open:
            if cond_entry_vals[i]:
                entries[i] = True
                pos_open = True
                entry_price = close_vals[i]
                entry_pos = i
            continue

        # posicion abierta: evaluar salida usando solo la barra actual (cerrada)
        bars_since = i - entry_pos
        ret_since = close_vals[i] / entry_price - 1

        if bars_since >= hold_bars or ret_since >= tp_pct:
            exits[i] = True
            pos_open = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits