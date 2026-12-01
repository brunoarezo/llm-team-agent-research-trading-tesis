import pandas as pd
import numpy as np

# Sesión de Londres en horas UTC (ventana fija del fenómeno, no es un parámetro
# libre porque no se optimiza: delimita DÓNDE vive el efecto, no CUÁNTO).
LONDON_START_HOUR = 7
LONDON_END_HOUR = 16

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (2, 16, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    """Índice común, log-spread y su z-score rolling, todo causal (sin lookahead)."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    horas = pd.Series(idx.hour, index=idx)
    en_londres = (horas >= LONDON_START_HOUR) & (horas < LONDON_END_HOUR)

    return idx, spread, media, desv, z, en_londres


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    idx, spread, media, desv, z, en_londres = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "en_londres": en_londres,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    idx, spread, media, desv, z, en_londres = _spread_zscore(df_a, df_b, ventana)

    n = len(idx)
    z_vals = z.to_numpy()
    london_vals = en_londres.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = sin posición, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        z_i = z_vals[i]
        in_london = bool(london_vals[i])
        z_is_nan = np.isnan(z_i)

        exited_this_bar = False

        if state != 0:
            bars_held = i - entry_bar
            z_exit_cond = (not z_is_nan) and (abs(z_i) <= z_exit)
            time_exit_cond = bars_held >= hold_max
            session_exit_cond = not in_london

            if z_exit_cond or time_exit_cond or session_exit_cond:
                if state == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                state = 0
                entry_bar = -1
                exited_this_bar = True

        if (not exited_this_bar) and state == 0 and in_london and (not z_is_nan):
            if z_i <= -z_entry:
                entradas_largo[i] = True
                state = 1
                entry_bar = i
            elif z_i >= z_entry:
                entradas_corto[i] = True
                state = -1
                entry_bar = i

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto