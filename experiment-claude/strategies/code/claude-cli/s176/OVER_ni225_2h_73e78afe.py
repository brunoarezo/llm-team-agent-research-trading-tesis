import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_mult": (0.3, 1.3, "float"),
    "n_rango": (5, 60, "int"),
    "min_close_pos": (0.0, 0.4, "float"),
    "sesion_bars": (2, 6, "int"),
    "hold_max": (1, 10, "int"),
}


def indicators(df, rango_mult, n_rango, min_close_pos, sesion_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Clave de jornada: solo depende de la marca temporal de la propia
    # barra (dato ya conocido en el momento en que la barra cierra), nunca
    # de barras futuras.
    day_key = df.index.floor("D")

    # Posicion (0-based) de la barra dentro de su jornada. Es una cuenta
    # causal: en la barra i solo cuenta barras anteriores del mismo dia
    # (incluida ella misma), nunca mira hacia adelante.
    bar_in_session = df.groupby(day_key).cumcount()

    # Maximo/minimo ACUMULADO dentro de la jornada hasta la barra actual
    # (incluida). A diferencia de un groupby(...).transform("max"), que
    # asignaria a TODAS las barras del dia el high/low del dia completo
    # (usando barras futuras de esa misma jornada), cummax/cummin solo usan
    # lo ya sucedido hasta la barra evaluada.
    session_high = high.groupby(day_key).cummax()
    session_low = low.groupby(day_key).cummin()
    session_range = session_high - session_low

    # Posicion relativa del cierre dentro del rango acumulado de la sesion
    # hasta esa misma barra (nunca usa el rango final del dia si la barra
    # evaluada no es la de cierre).
    safe_range = session_range.replace(0.0, np.nan)
    close_position = (close - session_low) / safe_range

    # Barra que se considera cierre de la sesion de Tokio segun el
    # parametro sesion_bars (numero de barras de 2h que forman la sesion).
    is_session_end = bar_in_session == (sesion_bars - 1)

    # Rango final de cada sesion, definido UNICAMENTE en su propia barra de
    # cierre (fuera de esa barra queda NaN: no se usa el rango de un dia
    # antes de que ese dia haya terminado).
    session_final_range = session_range.where(is_session_end)
    closed = session_final_range.dropna()

    # Media movil de las ultimas n_rango sesiones YA CERRADAS, calculada a
    # nivel de sesion (no de barra) y desplazada una posicion: en la
    # sesion K se usan las sesiones K-n_rango .. K-1, excluyendo la propia
    # sesion K de su promedio. shift(1) aqui es hacia el pasado (permitido),
    # nunca shift(-n).
    avg_closed = closed.rolling(window=n_rango, min_periods=n_rango).mean().shift(1)

    avg_prev_range = pd.Series(np.nan, index=df.index)
    avg_prev_range.loc[avg_closed.index] = avg_closed.values
    # Solo se propaga hacia adelante el ultimo valor YA conocido (barras
    # pasadas). No se usa bfill/interpolate en ningun punto.
    avg_prev_range = avg_prev_range.ffill()

    compression_ratio = session_range / avg_prev_range.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_in_session"] = bar_in_session.astype(float)
    out["session_high"] = session_high
    out["session_low"] = session_low
    out["session_range"] = session_range
    out["avg_prev_range"] = avg_prev_range
    out["compression_ratio"] = compression_ratio
    out["close_position"] = close_position
    out["compression_gap"] = compression_ratio - rango_mult
    out["close_pos_gap"] = close_position - min_close_pos
    return out


def generate_signals(df, rango_mult, n_rango, min_close_pos, sesion_bars, hold_max):
    ind = indicators(df, rango_mult, n_rango, min_close_pos, sesion_bars, hold_max)

    day_key = df.index.floor("D")
    bar_in_session = df.groupby(day_key).cumcount()
    is_session_start = (bar_in_session == 0).to_numpy()
    is_session_end = bar_in_session == (sesion_bars - 1)

    raw_entry = (
        is_session_end
        & ind["compression_ratio"].notna()
        & (ind["compression_ratio"] < rango_mult)
        & ind["close_position"].notna()
        & (ind["close_position"] > min_close_pos)
    ).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    # Bucle secuencial: en cada paso i solo se usa el estado acumulado
    # hasta i (barras pasadas y la actual), nunca informacion de barras
    # posteriores. Mantiene la posicion hasta la primera barra de la
    # siguiente sesion (is_session_start) o hasta hold_max barras si ese
    # arranque de sesion no llega antes (festivo / hueco de datos).
    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if is_session_start[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if (not in_position) and raw_entry[i] and not exits_arr[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits