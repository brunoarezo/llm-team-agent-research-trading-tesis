import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 8, "int"),
    "umbral_despl": (1.0, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def _weekend_mask(index):
    # Fin de semana cripto: sábado completo + domingo hasta las 22:00 UTC
    dow = index.dayofweek  # lunes=0 ... domingo=6
    hour = index.hour
    is_saturday = dow == 5
    is_sunday_before_cutoff = (dow == 6) & (hour < 22)
    return is_saturday | is_sunday_before_cutoff


def indicators(df, n_barras, umbral_despl, hold_bars):
    close = df["close"]
    ret = close.pct_change()

    # Retorno acumulado de las ultimas n_barras barras cerradas (sin mirar la barra actual en curso)
    cum_ret_n = close.pct_change(n_barras)

    # Desviacion tipica de los retornos de las ultimas 100 barras (rolling, no centrado, sin futuro)
    roll_std_100 = ret.rolling(window=100, min_periods=20).std()

    # Desplazamiento normalizado: cuantas sigmas se movio en las ultimas n_barras
    z_despl = cum_ret_n / roll_std_100

    weekend = pd.Series(_weekend_mask(df.index), index=df.index)

    # Precio de referencia: cierre previo al inicio de la secuencia de desplazamiento
    ref_close = close.shift(n_barras)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["cum_ret_n"] = cum_ret_n
    out["roll_std_100"] = roll_std_100
    out["z_despl"] = z_despl
    out["is_weekend_window"] = weekend.astype(float)
    out["ref_close"] = ref_close

    return out


def generate_signals(df, n_barras, umbral_despl, hold_bars):
    ind = indicators(df, n_barras, umbral_despl, hold_bars)
    close = df["close"]

    weekend = ind["is_weekend_window"] > 0.5
    z_despl = ind["z_despl"]
    ref_close = ind["ref_close"]

    valid = weekend & z_despl.notna() & ref_close.notna()

    raw_entry = valid & (z_despl < -umbral_despl)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    ref_close_vals = ref_close.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_pos = 0
    entry_ref_close = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            recovered = (not np.isnan(entry_ref_close)) and (close_vals[i] >= entry_ref_close)
            time_done = bars_in_pos >= hold_bars
            if recovered or time_done:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entry_ref_close = np.nan
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                entry_ref_close = ref_close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits