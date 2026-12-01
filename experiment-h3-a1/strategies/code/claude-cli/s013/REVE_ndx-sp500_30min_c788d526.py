import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (10, 60, "int"),
    "z_thr": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_bars": (4, 40, "int"),
}


def indicators(df_a, df_b, z_len, z_thr, exit_z, max_bars):
    # df_a = ndx, df_b = sp500
    idx = df_a.index
    close_a = df_a["close"]
    close_b = df_b["close"]

    minute_of_day = np.asarray(idx.hour) * 60 + np.asarray(idx.minute)

    # cierre de la sesión estadounidense (16:00) -> ancla de retorno acumulado
    ny_close_min = 16 * 60
    is_close_bar = minute_of_day == ny_close_min

    # ancla = último cierre de sesión ya conocido, disponible solo a partir de
    # la barra siguiente a la barra de cierre (shift(1) evita usar el propio
    # cierre en curso antes de que exista)
    anchor_a = close_a.where(is_close_bar).ffill().shift(1)
    anchor_b = close_b.where(is_close_bar).ffill().shift(1)

    ret_a = np.log(close_a / anchor_a)
    ret_b = np.log(close_b / anchor_b)

    spread = ret_a - ret_b
    spread_mean = spread.rolling(z_len).mean()
    spread_std = spread.rolling(z_len).std()

    z_raw = (spread - spread_mean) / spread_std
    z = z_raw.shift(1)  # desplazado una barra: decisión con info ya cerrada

    out = pd.DataFrame(index=idx)
    out["ret_ndx"] = ret_a
    out["ret_sp"] = ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_len, z_thr, exit_z, max_bars):
    ind = indicators(df_a, df_b, z_len, z_thr, exit_z, max_bars)
    idx = df_a.index
    z = ind["z"].to_numpy()

    minute_of_day = np.asarray(idx.hour) * 60 + np.asarray(idx.minute)

    ny_open_min = 9 * 60 + 30          # apertura de Nueva York
    eu_start_min = 3 * 60              # inicio de sesión europea
    eu_end_min = ny_open_min           # la ventana europea termina al abrir NY
    first_hour_close_min = ny_open_min + 60  # cierre de la 1ª hora de NY

    eu_window = (minute_of_day >= eu_start_min) & (minute_of_day < eu_end_min)
    first_hour_close = minute_of_day == first_hour_close_min

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0   # 0 plano, 1 largo spread (largo ndx / corto sp500), -1 corto spread
    entry_i = -1

    for i in range(n):
        zi = z[i]
        if position == 0:
            if eu_window[i] and not np.isnan(zi):
                if zi < -z_thr:
                    entries_long[i] = True
                    position = 1
                    entry_i = i
                elif zi > z_thr:
                    entries_short[i] = True
                    position = -1
                    entry_i = i
        else:
            bars_held = i - entry_i
            converged = (not np.isnan(zi)) and (abs(zi) < exit_z)
            timed_out = bars_held >= max_bars
            arb_window_close = bool(first_hour_close[i]) and (i > entry_i)

            if converged or timed_out or arb_window_close:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_i = -1

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto