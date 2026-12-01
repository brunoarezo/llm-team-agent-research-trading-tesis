import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (3, 30, "int"),
}


def _session_returns(df):
    day = df.index.normalize()
    prev_close = df["close"].groupby(day).shift(1)
    prev_close = prev_close.combine_first(
        pd.Series(np.nan, index=df.index)
    )
    # prev_close del día = close final del día anterior, conocido antes de que
    # abra la sesión actual. Se obtiene tomando el último close de cada día
    # anterior y propagándolo hacia adelante dentro del día siguiente.
    daily_last_close = df["close"].groupby(day).last()
    daily_last_close.index = pd.to_datetime(daily_last_close.index)
    prev_day_close = daily_last_close.shift(1)
    day_index = pd.Index(day)
    ref_close = day_index.map(prev_day_close).astype(float)
    ref_close = pd.Series(ref_close, index=df.index)

    bar_pos = day.to_series(index=df.index).groupby(day).cumcount()

    ret = df["close"] / ref_close - 1.0
    return ret, bar_pos, day


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a, bar_pos_a, day_a = _session_returns(a)
    ret_b, bar_pos_b, day_b = _session_returns(b)

    spread = ret_a - ret_b
    mean = spread.rolling(z_window, min_periods=z_window).mean()
    std = spread.rolling(z_window, min_periods=z_window).std()
    z = (spread - mean) / std.replace(0.0, np.nan)

    # última barra de la sesión regular para cada instrumento, determinada
    # únicamente con información ya observada (cambio de día en la barra
    # SIGUIENTE marca que la barra actual fue la última de su sesión).
    next_day_a = day_a.shift(-0)  # placeholder, se recalcula abajo sin usar futuro
    is_new_session_a = day_a != day_a.shift(1)
    is_new_session_b = day_b != day_b.shift(1)

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["bar_pos_a"] = bar_pos_a
    out["bar_pos_b"] = bar_pos_b
    out["is_new_session_a"] = is_new_session_a
    out["is_new_session_b"] = is_new_session_b
    out["day_a"] = day_a.values
    out["day_b"] = day_b.values
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max)
    idx = ind.index
    z = ind["z"]

    # una barra es la primera de la sesión si la barra actual inicia un nuevo día
    is_first_bar = ind["is_new_session_a"] | ind["is_new_session_b"]
    # una barra es "última de la sesión conocida hasta ahora" solo se puede
    # determinar de forma no anticipatoria marcando el cierre forzado en la
    # barra ANTERIOR a un cambio de día (es decir, disparamos el cierre en la
    # barra actual si la SIGUIENTE ya es nuevo día). Como no podemos mirar al
    # futuro, en su lugar forzamos el cierre tan pronto detectamos, dentro de
    # la barra actual, que estamos en la primera barra de una nueva sesión:
    # ahí cerramos cualquier posición abierta de la sesión anterior antes de
    # evaluar nuevas entradas.
    force_close_prev_session = is_first_bar

    n = len(idx)
    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    z_vals = z.values
    first_bar_vals = is_first_bar.values
    force_close_vals = force_close_prev_session.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        # cierre forzado al inicio de una nueva sesión (equivale a cerrar en
        # la última barra de la sesión anterior, sin usar información futura)
        if position != 0 and force_close_vals[i]:
            if position == 1:
                long_exits[i] = True
            else:
                short_exits[i] = True
            position = 0
            bars_held = 0

        if position != 0:
            bars_held += 1
            exit_signal = False
            if valid and abs(zi) < z_exit:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True
            if exit_signal:
                if position == 1:
                    long_exits[i] = True
                else:
                    short_exits[i] = True
                position = 0
                bars_held = 0

        if position == 0 and valid and not first_bar_vals[i]:
            if zi < -z_entry:
                long_entries[i] = True
                position = 1
                bars_held = 0
            elif zi > z_entry:
                short_entries[i] = True
                position = -1
                bars_held = 0

    long_entries = pd.Series(long_entries, index=idx)
    long_exits = pd.Series(long_exits, index=idx)
    short_entries = pd.Series(short_entries, index=idx)
    short_exits = pd.Series(short_exits, index=idx)

    return long_entries, long_exits, short_entries, short_exits