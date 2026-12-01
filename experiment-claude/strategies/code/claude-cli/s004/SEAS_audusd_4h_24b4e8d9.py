import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "n_look": (3, 24, "int"),
    "filter_pct": (0.5, 8.0, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_pct": (0.5, 6.0, "float"),
}


def indicators(df, dow_entry, n_look, filter_pct, hold_bars, stop_pct):
    close = df["close"]

    # Retorno acumulado (en %) de las ultimas n_look barras, solo con info pasada
    roll_ret_pct = (close / close.shift(n_look) - 1.0) * 100.0

    # Marca de dia de la semana de cada barra (0=lunes ... 4=viernes, fines de semana quedan >=5)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Identificador de semana ISO para agrupar y detectar la primera barra del dia objetivo por semana
    week_id = pd.Series(df.index.isocalendar().week.values, index=df.index).astype(int) \
        + pd.Series(df.index.isocalendar().year.values, index=df.index).astype(int) * 100

    out = pd.DataFrame(index=df.index)
    out["roll_ret_pct"] = roll_ret_pct
    out["dow"] = dow
    out["week_id"] = week_id
    return out


def generate_signals(df, dow_entry, n_look, filter_pct, hold_bars, stop_pct):
    close = df["close"]
    ind = indicators(df, dow_entry, n_look, filter_pct, hold_bars, stop_pct)

    roll_ret_pct = ind["roll_ret_pct"]
    dow = ind["dow"]
    week_id = ind["week_id"]

    is_target_dow = dow == dow_entry
    # Primera barra de ese dia objetivo dentro de cada semana (evita multiples entradas el mismo dia)
    first_bar_of_day = is_target_dow & (week_id != week_id.shift(1).where(is_target_dow, week_id))
    # Version robusta: marca True solo en la primera barra consecutiva donde is_target_dow pasa de False a True
    first_bar_of_day = is_target_dow & (~is_target_dow.shift(1).fillna(False))

    # Filtro de liquidez: no entrar tras un desplome reciente
    liquidity_ok = roll_ret_pct > -filter_pct

    entries = (first_bar_of_day & liquidity_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        stop_level = entry_price * (1.0 - stop_pct / 100.0)
        target_exit = min(i + hold_bars, n - 1)

        exit_pos = target_exit
        # Buscar si el stop se toca antes del cierre programado (usando cierres, sin mirar al futuro)
        for j in range(i + 1, target_exit + 1):
            if close_arr[j] <= stop_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits