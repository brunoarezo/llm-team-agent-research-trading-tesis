import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (8, 10, "int"),
    "gap_min": (-6.0, -1.0, "float"),
    "hold_bars": (1, 3, "int"),
    "hora_cierre_eu": (16, 18, "int"),
}


def _first_bar_of_session_mask(df, hora_apertura):
    hours = df.index.hour
    is_open_hour = hours == hora_apertura
    new_day = pd.Series(df.index.date, index=df.index)
    day_changed = new_day != new_day.shift(1)
    return is_open_hour & (is_open_hour & (~is_open_hour.shift(1, fill_value=False)))


def indicators(df, hora_apertura, gap_min, hold_bars, hora_cierre_eu):
    hours = df.index.index if False else df.index.hour
    dates = pd.Series(df.index.date, index=df.index)

    is_open_bar = (hours == hora_apertura)
    is_close_bar = (hours == (hora_cierre_eu - 1))

    # Cierre de la ultima barra de sesion europea de CADA dia (se propaga hacia adelante
    # y luego se referencia con shift(1) para usar el del dia anterior, sin mirar el actual)
    close_at_session_close = df["close"].where(is_close_bar)
    prev_session_close = close_at_session_close.ffill().shift(1)

    # Retorno nocturno: close de la primera barra de apertura vs close de sesion europea previa
    overnight_return = (df["close"] / prev_session_close) - 1.0
    overnight_return = overnight_return.where(is_open_bar)

    out = pd.DataFrame(index=df.index)
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["prev_session_close"] = prev_session_close
    out["overnight_return_pct"] = overnight_return * 100.0
    return out


def generate_signals(df, hora_apertura, gap_min, hold_bars, hora_cierre_eu):
    ind = indicators(df, hora_apertura, gap_min, hold_bars, hora_cierre_eu)

    hours = df.index.hour
    is_open_bar = ind["is_open_bar"]
    is_close_bar = ind["is_close_bar"]
    overnight_ret_pct = ind["overnight_return_pct"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(
        is_open_bar.values & overnight_ret_pct.notna().values & (overnight_ret_pct.values >= gap_min)
    )[0]

    close_bar_positions = np.where(is_close_bar.values)[0]

    for pos in entry_idx_positions:
        entries.iloc[pos] = True

        # Salida por tiempo: cierre de la barra hold_bars despues de la entrada
        exit_pos_time = pos + hold_bars
        if exit_pos_time >= n:
            exit_pos_time = n - 1

        # Salida incondicional: cierre de la sesion europea del mismo dia (no arrastrar a la noche)
        exit_pos_session = None
        for cp in close_bar_positions:
            if cp >= pos:
                exit_pos_session = cp
                break

        if exit_pos_session is not None:
            final_exit_pos = min(exit_pos_time, exit_pos_session)
        else:
            final_exit_pos = exit_pos_time

        exits.iloc[final_exit_pos] = True

    return entries, exits