import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 16, "int"),
    "n_lookback": (3, 20, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, n_lookback, hold_bars):
    close = df["close"]

    ret_lookback = close.pct_change(n_lookback)

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    is_entry_hour = pd.Series(df.index.hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_lookback"] = ret_lookback
    out["is_friday"] = is_friday.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    return out


def generate_signals(df, hora_entrada, n_lookback, hold_bars):
    close = df["close"]
    idx = df.index

    ret_lookback = close.pct_change(n_lookback)

    is_friday = pd.Series(idx.dayofweek == 4, index=idx)
    is_entry_hour = pd.Series(idx.hour == hora_entrada, index=idx)

    entries = is_friday & is_entry_hour & (ret_lookback < 0)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=idx)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(idx)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        # Salvaguarda adicional: forzar cierre si por algún motivo
        # la barra de salida cayera ya en fin de semana (sábado).
    # Cierre forzoso antes del fin de semana: si alguna posición sigue
    # abierta y la siguiente barra es ya sábado, se cierra en la última
    # barra de sesión del viernes.
    is_saturday = pd.Series(idx.dayofweek == 5, index=idx)
    friday_to_saturday_gap = is_saturday & (~is_saturday.shift(1).fillna(False))
    exits = exits | friday_to_saturday_gap

    return entries, exits