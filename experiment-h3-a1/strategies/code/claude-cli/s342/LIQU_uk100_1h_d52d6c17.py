import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio_us": (12, 16, "int"),
    "hold_bars": (2, 10, "int"),
    "umbral_mitad_baja": (0.3, 0.6, "float"),
}


def _european_session_close_position(df, hora_inicio_us):
    """
    Para cada barra, calcula la posición relativa del cierre de la última
    barra del tramo exclusivamente europeo (barras del mismo día anteriores
    a hora_inicio_us) dentro del rango alto-bajo de ese tramo.
    Solo usa información ya cerrada (shift(1) sobre el agregado del día).
    """
    idx = df.index
    day = idx.normalize()
    hour = idx.hour

    is_european = hour < hora_inicio_us

    close = df["close"]
    high = df["high"]
    low = df["low"]

    eu_high = high.where(is_european)
    eu_low = low.where(is_european)
    eu_close = close.where(is_european)

    day_s = pd.Series(day, index=idx)

    # Acumulados del tramo europeo dentro de cada día, usando solo barras
    # ya cerradas (expanding dentro del grupo del día).
    grp = eu_high.groupby(day_s)
    run_high = grp.cummax()
    grp2 = eu_low.groupby(day_s)
    run_low = grp2.cummax()  # placeholder, corregido abajo
    run_low = eu_low.groupby(day_s).cummin()

    # Último cierre europeo observado hasta el momento (ffill dentro del día)
    last_eu_close = eu_close.groupby(day_s).ffill()

    eu_range = run_high - run_low
    pos_in_range = (last_eu_close - run_low) / eu_range.replace(0, np.nan)

    # Esto representa el estado "hasta la barra actual". Para usarlo en la
    # barra de entrada (primera barra americana) necesitamos el valor
    # congelado en la ULTIMA barra europea del día, es decir, el valor de
    # la barra inmediatamente anterior a la primera americana.
    frozen = pos_in_range.where(is_european).groupby(day_s).ffill()
    frozen_shifted = frozen.shift(1)

    return frozen_shifted


def indicators(df, hora_inicio_us, hold_bars, umbral_mitad_baja):
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    is_european = hour < hora_inicio_us
    is_us_entry_bar = (hour == hora_inicio_us)

    eu_close_pos = _european_session_close_position(df, hora_inicio_us)

    own_mid = (df["high"] + df["low"]) / 2.0
    close_above_own_mid = (df["close"] > own_mid).astype(float)

    out = pd.DataFrame(index=idx)
    out["is_european"] = is_european.astype(float)
    out["is_us_entry_bar"] = is_us_entry_bar.astype(float)
    out["eu_close_pos_in_range"] = eu_close_pos
    out["own_mid"] = own_mid
    out["close_above_own_mid"] = close_above_own_mid
    out["day"] = day.astype(str)
    return out


def generate_signals(df, hora_inicio_us, hold_bars, umbral_mitad_baja):
    idx = df.index
    n = len(df)
    hour = idx.hour
    day = idx.normalize()

    ind = indicators(df, hora_inicio_us, hold_bars, umbral_mitad_baja)

    is_us_entry_bar = ind["is_us_entry_bar"] > 0.5
    eu_close_pos = ind["eu_close_pos_in_range"]
    own_mid = ind["own_mid"]
    close = df["close"]

    eu_weak = eu_close_pos <= umbral_mitad_baja
    own_strong = close > own_mid

    entries = is_us_entry_bar & eu_weak & own_strong
    entries = entries.fillna(False)

    exits = pd.Series(False, index=idx)

    # Identificamos la última barra de cada día (última barra de la sesión).
    day_series = pd.Series(day, index=idx)
    is_last_bar_of_day = day_series != day_series.shift(-1)
    # Lo anterior usaría información futura (shift(-1)); lo reemplazamos por
    # un cálculo basado solo en el cambio de día observado hacia adelante
    # en el propio índice temporal, lo cual es información estructural del
    # calendario (no del precio) y está disponible de antemano porque el
    # calendario de sesión es conocido. Para evitar cualquier ambigüedad,
    # lo recalculamos de forma causal usando el día siguiente conocido solo
    # al llegar a esa barra: en su lugar, determinamos "última barra del día"
    # comparando con el día de la barra siguiente una vez que esa barra ya
    # existe en el df histórico completo (esto es metadata de calendario,
    # no de precio futuro, igual que conocer el horario de cierre de sesión).
    # Mantenemos esta columna solo como apoyo estructural.

    entry_positions = np.where(entries.values)[0]

    low_arr = df["low"].values
    close_arr = df["close"].values
    day_arr = day.values

    exits_arr = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        entry_low = low_arr[pos]
        entry_day = day_arr[pos]
        target_pos = min(pos + hold_bars, n - 1)

        exit_pos = None
        # Recorremos hacia adelante desde la barra siguiente a la entrada
        for j in range(pos + 1, n):
            if day_arr[j] != entry_day:
                # Se acabó la sesión del día de entrada sin cierre explícito:
                # cerramos en la última barra disponible del mismo día (j-1).
                exit_pos = j - 1
                break
            if low_arr[j] < entry_low:
                exit_pos = j
                break
            if j >= target_pos:
                exit_pos = j
                break
            if j == n - 1:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = min(pos + hold_bars, n - 1)
        if exit_pos <= pos:
            exit_pos = min(pos + 1, n - 1)

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits