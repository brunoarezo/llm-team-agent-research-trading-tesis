import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_caida": (0.002, 0.02, "float"),
    "umbral_rango": (0.5, 1.5, "float"),
    "hold_bars": (1, 8, "int"),
    "ventana_rango": (10, 60, "int"),
}


def _session_stats(df, ventana_rango):
    """Calcula agregados por sesión (día) usando solo datos ya cerrados."""
    session_date = pd.Series(df.index.date, index=df.index)

    grp = df.groupby(session_date)
    session_open = grp["open"].first()
    session_high = grp["high"].max()
    session_low = grp["low"].min()
    session_close = grp["close"].last()

    ret_dia = session_close / session_open - 1.0
    daily_range = session_high - session_low

    # media móvil del rango diario, usando solo sesiones ANTERIORES a la propia
    trailing_mean_range = (
        daily_range.rolling(ventana_rango, min_periods=ventana_rango).mean().shift(1)
    )
    rango_rel = daily_range / trailing_mean_range

    # valores de la sesión PREVIA, tal como los vería la primera barra del día siguiente
    prev_ret = ret_dia.shift(1)
    prev_rango_rel = rango_rel.shift(1)
    prev_high = session_high.shift(1)

    return session_date, prev_ret, prev_rango_rel, prev_high


def indicators(df, umbral_caida, umbral_rango, hold_bars, ventana_rango):
    # hold_bars no interviene en los indicadores continuos (solo afecta la salida),
    # pero se declara para cumplir el contrato.
    session_date, prev_ret, prev_rango_rel, prev_high = _session_stats(df, ventana_rango)

    ret_dia_prev_bar = session_date.map(prev_ret)
    rango_rel_prev_bar = session_date.map(prev_rango_rel)
    session_high_prev_bar = session_date.map(prev_high)

    is_first_bar = session_date.ne(session_date.shift(1))
    bar_range = df["close"] - df["open"]

    out = pd.DataFrame(
        {
            "ret_dia_prev": ret_dia_prev_bar,
            "rango_rel_prev": rango_rel_prev_bar,
            "session_high_prev": session_high_prev_bar,
            "is_first_bar": is_first_bar.astype(float),
            "bar_close_minus_open": bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_caida, umbral_rango, hold_bars, ventana_rango):
    ind = indicators(df, umbral_caida, umbral_rango, hold_bars, ventana_rango)

    ret_dia_prev_bar = ind["ret_dia_prev"]
    rango_rel_prev_bar = ind["rango_rel_prev"]
    session_high_prev_bar = ind["session_high_prev"]
    is_first_bar = ind["is_first_bar"].astype(bool)

    cond = (
        is_first_bar
        & (ret_dia_prev_bar < -umbral_caida)
        & (rango_rel_prev_bar < umbral_rango)
        & (df["close"] < df["open"])
    )
    entries = cond.fillna(False)

    n = len(df)
    dates_arr = pd.Series(df.index.date, index=df.index).values
    highs = df["high"].values
    thresholds = session_high_prev_bar.values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries_arr)

    for pos in entry_positions:
        target_price = thresholds[pos]
        day = dates_arr[pos]
        exit_pos = None

        for j in range(pos + 1, n):
            if dates_arr[j] != day:
                # cambia la sesión: salir en el cierre de la última barra del día de entrada
                exit_pos = j - 1
                break
            if not np.isnan(target_price) and highs[j] >= target_price:
                exit_pos = j
                break
            if (j - pos) >= hold_bars:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = n - 1  # se acaban los datos: cerrar en la última barra disponible
        if exit_pos <= pos:
            exit_pos = min(pos + 1, n - 1)

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits