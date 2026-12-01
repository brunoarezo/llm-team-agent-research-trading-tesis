import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_win": (4, 40, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "n_vol": (10, 100, "int"),
    "hold_max": (4, 40, "int"),
}

# Hora fija y conocida de antemano (calendario de sesion regular, exogena a
# los precios): ultima barra de 15min que abre dentro de la sesion 9:30-16:00.
# No depende de ninguna fila futura del dataframe, solo del propio timestamp
# de la barra actual.
_SESSION_LAST_BAR_TIME = pd.Timestamp("15:45:00").time()


def _common_frame(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return idx, a, b


def indicators(df_a, df_b, n_win, z_ent, n_vol, hold_max):
    idx, a, b = _common_frame(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    ret_a = log_a - log_a.shift(n_win)
    ret_b = log_b - log_b.shift(n_win)
    d = ret_a - ret_b  # diferencia de retornos acumulados en la ventana (d_t)

    s = d.rolling(n_vol, min_periods=n_vol).std()  # vol conjunta de d (s_t)

    # Valores de la barra cerrada anterior, para decidir la entrada solo con
    # informacion previa a la barra de ejecucion.
    d_prev = d.shift(1)
    s_prev = s.shift(1)
    z_prev = d_prev / s_prev.replace(0.0, np.nan)

    is_last_bar = pd.Series(idx.time == _SESSION_LAST_BAR_TIME, index=idx)
    session_day = pd.Series(idx.date, index=idx)

    out = pd.DataFrame(
        {
            "d": d,
            "s": s,
            "d_prev": d_prev,
            "s_prev": s_prev,
            "z_prev": z_prev,
            "is_last_bar_of_session": is_last_bar,
            "session_day": session_day,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_win, z_ent, n_vol, hold_max):
    ind = indicators(df_a, df_b, n_win, z_ent, n_vol, hold_max)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    d = ind["d"]
    d_prev = ind["d_prev"]
    s_prev = ind["s_prev"]
    is_last_bar = ind["is_last_bar_of_session"]
    day = ind["session_day"]

    position = 0  # 0 = plano, 1 = largo el spread (msft/A), -1 = corto el spread
    bars_in_pos = 0
    entry_day = None

    for i in range(len(idx)):
        dp = d_prev.iloc[i]
        sp = s_prev.iloc[i]
        dc = d.iloc[i]
        last_bar = bool(is_last_bar.iloc[i])
        today = day.iloc[i]

        if position != 0:
            bars_in_pos += 1
            # Fin de sesion del dia de entrada: se fuerza el cierre en la
            # ultima barra conocida de esa sesion (no requiere mirar barras
            # futuras, solo el timestamp de la barra actual).
            force_session_close = last_bar or (entry_day is not None and today != entry_day)
            hold_expired = bars_in_pos >= hold_max
            cross_zero = (position == 1 and dc >= 0.0) or (position == -1 and dc <= 0.0)

            if cross_zero or hold_expired or force_session_close:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
                entry_day = None
                continue  # no reabrir en la misma barra del cierre

        if position == 0 and not last_bar and pd.notna(dp) and pd.notna(sp) and sp > 0.0:
            if dp < -z_ent * sp:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
                entry_day = today
            elif dp > z_ent * sp:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
                entry_day = today

    return entries_long, exits_long, entries_short, exits_short