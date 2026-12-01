import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# QQQ 1h: ruptura del rango de la primera hora con colchon exigente,
# salida obligatoria al cierre de sesion.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "r": (1, 4, "int"),      # numero de barras iniciales de sesion que definen el rango de apertura
    "b": (10, 70, "float"),  # colchon de ruptura sobre or_high, en basis points
    "s": (0.3, 2.5, "float"),  # stop de salida, en multiplos de or_atr (ATR de las r barras iniciales)
}


def _session_components(df, r):
    """Calcula, sin usar informacion futura, los componentes de sesion:
    - session_date: fecha de la sesion (NaT si la barra es premercado, hora de broker 15)
    - bar_pos: posicion 0-indexada de la barra dentro de la sesion
    - or_high: maximo del high de las primeras r barras de la sesion, conocido
      recien a partir de que esas r barras cerraron (bar_pos >= r-1)
    - or_atr: media del rango verdadero (true range) de esas mismas r barras,
      con el mismo criterio de disponibilidad que or_high
    """
    idx = df.index
    hour = idx.hour

    # La sesion de contado son las barras con hora de broker >= 16.
    # La barra de hora 15 es premercado y queda excluida (session_date = NaT).
    session_valid = hour >= 16
    session_date_raw = pd.Series(idx.normalize(), index=idx)
    session_date = session_date_raw.where(session_valid)

    # True range clasico, usando solo el close de la barra anterior (pasado).
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Posicion 0-indexada de cada barra dentro de su sesion.
    bar_pos = session_date.groupby(session_date).cumcount().astype(float)
    bar_pos = bar_pos.where(session_valid)

    # Mascara de las r primeras barras de cada sesion (la ventana que define el rango).
    first_r_mask = session_valid & (bar_pos < r)

    high_masked = df["high"].where(first_r_mask)
    tr_masked = tr.where(first_r_mask)

    or_high_raw = high_masked.groupby(session_date).transform("max")
    or_atr_raw = tr_masked.groupby(session_date).transform("mean")

    # El valor solo existe (no es informacion futura) desde que la r-esima
    # barra de la sesion cerro, es decir desde bar_pos >= r-1.
    known_mask = session_valid & (bar_pos >= (r - 1))
    or_high = or_high_raw.where(known_mask)
    or_atr = or_atr_raw.where(known_mask)

    return session_date, bar_pos, or_high, or_atr, hour


def indicators(df, r, b, s):
    session_date, bar_pos, or_high, or_atr, hour = _session_components(df, r)

    entry_threshold = or_high * (1.0 + b / 10000.0)
    stop_level = or_high - s * or_atr  # solo informativo; el stop real usa el precio de entrada

    out = pd.DataFrame(
        {
            "or_high": or_high,
            "or_atr": or_atr,
            "bar_pos": bar_pos,
            "entry_threshold": entry_threshold,
            "stop_level_ref": stop_level,
            "broker_hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, r, b, s):
    session_date, bar_pos, or_high, or_atr, hour = _session_components(df, r)
    entry_threshold = or_high * (1.0 + b / 10000.0)

    close_arr = df["close"].to_numpy()
    hour_arr = hour.to_numpy()
    bar_pos_arr = bar_pos.to_numpy()
    or_high_arr = or_high.to_numpy()
    or_atr_arr = or_atr.to_numpy()
    threshold_arr = entry_threshold.to_numpy()
    session_date_arr = session_date.to_numpy()
    session_valid_arr = ~pd.isna(session_date_arr)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    session_entry_taken = False
    prev_session_key = None

    for i in range(n):
        if not session_valid_arr[i]:
            # Barra de premercado: no se opera, se reinicia el estado de sesion.
            prev_session_key = None
            continue

        key = session_date_arr[i]
        if key != prev_session_key:
            # Nueva sesion: ninguna entrada tomada aun en ella.
            session_entry_taken = False
            prev_session_key = key

        h = hour_arr[i]
        c = close_arr[i]

        # --- Logica de salida (si hay posicion abierta) ---
        if in_position:
            do_exit = False
            if h == 23:
                do_exit = True
            elif not np.isnan(or_high_arr[i]) and c < or_high_arr[i]:
                do_exit = True
            elif not np.isnan(or_atr_arr[i]) and c < (entry_price - s * or_atr_arr[i]):
                do_exit = True

            if do_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan

        # --- Logica de entrada ---
        # Solo en barras posteriores a las r primeras de la sesion, sin posicion
        # abierta y sin haber tomado ya una entrada en esta sesion.
        if (
            (not in_position)
            and (not session_entry_taken)
            and bar_pos_arr[i] >= r
            and not np.isnan(threshold_arr[i])
            and c > threshold_arr[i]
        ):
            entries_arr[i] = True
            in_position = True
            entry_price = c
            session_entry_taken = True

            # Si la entrada ocurre en la ultima barra de la sesion, se cierra
            # igual en esa misma barra: nunca queda abierta de una sesion a otra.
            if h == 23:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits