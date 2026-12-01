import pandas as pd
import numpy as np

PARAM_SPACE = {
    "j": (2, 4, "int"),
    "m": (12, 24, "int"),
}

C_BUFFER = 0.4
ATR_WINDOW = 60
ENTRY_HOURS = {16, 18, 20}
CASH_HOURS = {16, 18, 20, 22}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def _session_id(df):
    # Identifica la jornada de broker: una nueva jornada empieza en la barra
    # de hora 00:00 (apertura del dia de broker). Se numera de forma creciente.
    hours = df.index.hour
    new_session = (hours == 0).astype(int)
    session_id = new_session.cumsum()
    return pd.Series(session_id, index=df.index)


def _ceiling_j(df, j):
    # Techo_j: maximo de los high de las barras con hora de broker en
    # CASH_HOURS (contado de EE.UU. abierto), de las j jornadas de broker
    # YA CERRADAS, calculado al abrir cada jornada y congelado durante ella.
    hours = df.index.hour
    cash_open = pd.Series(hours, index=df.index).isin(CASH_HOURS)
    session_id = _session_id(df)

    # high solo en barras de contado abierto, NaN en el resto
    cash_high = df["high"].where(cash_open)

    # maximo de high de contado, por jornada
    session_max = cash_high.groupby(session_id).max()

    # para cada jornada, techo_j = max de los session_max de las j jornadas
    # anteriores (ya cerradas). rolling sobre la serie de maximos por sesion,
    # luego shift(1) para excluir la jornada actual y usar solo cerradas.
    session_max_sorted = session_max.sort_index()
    rolled = session_max_sorted.rolling(window=j, min_periods=j).max()
    rolled_lagged = rolled.shift(1)  # excluye la jornada en curso

    # mapear de vuelta a cada barra segun su session_id (congelado toda la jornada)
    techo = session_id.map(rolled_lagged)
    return techo


def indicators(df, j, m):
    j = int(j)
    m = int(m)

    tr = _true_range(df)
    atr60 = tr.rolling(window=ATR_WINDOW, min_periods=ATR_WINDOW).mean().shift(1)

    techo_j = _ceiling_j(df, j)

    hours = df.index.hour
    is_entry_hour = pd.Series(hours, index=df.index).isin(ENTRY_HOURS)

    breakout_level = techo_j + C_BUFFER * atr60
    raw_breakout = (df["close"] > breakout_level) & is_entry_hour

    out = pd.DataFrame(index=df.index)
    out["techo_j"] = techo_j
    out["atr60"] = atr60
    out["breakout_level"] = breakout_level
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["raw_breakout"] = raw_breakout.astype(float)
    return out


def generate_signals(df, j, m):
    j = int(j)
    m = int(m)

    ind = indicators(df, j, m)
    techo_j = ind["techo_j"]
    atr60 = ind["atr60"]
    raw_breakout = ind["raw_breakout"].astype(bool)

    n = len(df)
    hours = df.index.hour.to_numpy()
    close = df["close"].to_numpy()
    techo_vals = techo_j.to_numpy()
    atr_vals = atr60.to_numpy()
    raw_vals = raw_breakout.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_bars = max(10, min(24, 6 * j))

    in_position = False
    entry_idx = -1
    nivel_e = np.nan
    atr_e = np.nan
    bars_since_conquest = m  # permite entrar desde el inicio si se cumple todo lo demas
    pending_exit = False

    for i in range(n):
        if np.isnan(techo_vals[i]) or np.isnan(atr_vals[i]):
            # sin nivel/atr valido todavia
            if in_position and pending_exit and hours[i] != 0:
                exits[i] = True
                in_position = False
                pending_exit = False
            bars_since_conquest += 1
            continue

        conquest_now = raw_vals[i]

        if in_position:
            # evaluar condiciones de salida sobre la barra actual (si es operable)
            is_operable = hours[i] != 0

            stop_hit = close[i] < (nivel_e - C_BUFFER * atr_e)
            time_hit = (i - entry_idx) >= hold_bars
            should_exit = stop_hit or time_hit or pending_exit

            if should_exit:
                if is_operable:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                else:
                    # barra de las 00:00: diferir la salida a la siguiente barra operable
                    pending_exit = True
            # dormancia sigue contando aunque haya posicion abierta
            if conquest_now:
                bars_since_conquest = 0
            else:
                bars_since_conquest += 1
            continue

        # sin posicion abierta: evaluar entrada
        if conquest_now and bars_since_conquest >= m:
            entries[i] = True
            in_position = True
            entry_idx = i
            nivel_e = techo_vals[i]
            atr_e = atr_vals[i]
            bars_since_conquest = 0
        else:
            if conquest_now:
                bars_since_conquest = 0
            else:
                bars_since_conquest += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits