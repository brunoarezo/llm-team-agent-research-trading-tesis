import pandas as pd
import numpy as np

PARAM_SPACE = {
    "j": (1, 3, "int"),
    "m": (24, 44, "int"),
}

C = 0.4  # colchon unico, compartido entre entrada y salida, NO optimizable

BROKER_HOURS_SESSION = {16, 18, 20, 22}
BROKER_HOURS_ENTRY = {16, 18, 20}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _broker_hour(df):
    return pd.Series(df.index.hour, index=df.index)


def _broker_day_id(df):
    # Una jornada de broker empieza en la barra de las 00:00 y agrupa hasta la
    # siguiente barra de 00:00 (exclusive). Se usa solo para delimitar
    # "jornadas ya cerradas" y detectar la apertura de cada jornada.
    hour = _broker_hour(df)
    new_day = (hour == 0)
    return new_day.cumsum()


def _session_ceiling_per_day(df):
    # Maximo de los high de las barras de sesion de contado (horas en
    # {16,18,20,22}) agrupado por jornada de broker.
    hour = _broker_hour(df)
    day_id = _broker_day_id(df)
    in_session = hour.isin(BROKER_HOURS_SESSION)
    high_session = df["high"].where(in_session)
    df_tmp = pd.DataFrame({"day_id": day_id, "high_session": high_session})
    day_max = df_tmp.groupby("day_id")["high_session"].max()
    return day_id, day_max


def indicators(df, j, m):
    atr60 = _true_range(df).rolling(window=60, min_periods=60).mean().shift(1)

    day_id, day_max_series = _session_ceiling_per_day(df)
    n = len(df)
    hour = _broker_hour(df).to_numpy()
    day_id_arr = day_id.to_numpy()

    # mapa day_id -> techo de sesion de ESE dia (solo horas de sesion)
    day_max_map = day_max_series.to_dict()

    unique_days = np.unique(day_id_arr)
    # techo_j: para cada jornada d, el maximo de los techos de sesion de las
    # j jornadas INMEDIATAMENTE anteriores ya cerradas (d-j .. d-1).
    techo_by_day = {}
    sorted_days = list(unique_days)
    day_max_vals = {d: day_max_map.get(d, np.nan) for d in sorted_days}
    for idx, d in enumerate(sorted_days):
        lo = idx - j
        if lo < 0:
            techo_by_day[d] = np.nan
            continue
        window_vals = [day_max_vals.get(sorted_days[k], np.nan) for k in range(lo, idx)]
        arr = np.array(window_vals, dtype=float)
        if np.all(np.isnan(arr)):
            techo_by_day[d] = np.nan
        else:
            techo_by_day[d] = np.nanmax(arr)

    techo_j_arr = np.array([techo_by_day[d] for d in day_id_arr], dtype=float)
    techo_j = pd.Series(techo_j_arr, index=df.index)

    close = df["close"]
    nivel_superado = close - (techo_j + C * atr60)

    out = pd.DataFrame(index=df.index)
    out["atr60"] = atr60
    out["techo_j"] = techo_j
    out["nivel_superado"] = nivel_superado
    out["hour"] = hour
    out["day_id"] = day_id_arr
    return out


def generate_signals(df, j, m):
    ind = indicators(df, j, m)
    n = len(df)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    atr60 = ind["atr60"].to_numpy()
    techo_j = ind["techo_j"].to_numpy()
    hour = ind["hour"].to_numpy()

    valid = ~np.isnan(atr60) & ~np.isnan(techo_j)
    breakout_level = techo_j + C * atr60
    cond_breakout = valid & (close > breakout_level)
    entry_hour_ok = np.isin(hour, list(BROKER_HOURS_ENTRY))

    hold_bars = max(10, min(24, 6 * j))

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_breakout_block = -1  # contador de barras desde el ultimo "evento" que activa dormancia
    nivel_e = np.nan
    bars_in_trade = 0
    pending_exit = False  # salida diferida si la condicion cae en la barra de 00:00

    # last_signal_bar: indice de la ultima barra en que cond_breakout fue True
    # o en que hubo posicion abierta (para contar dormancia incluyendo
    # barras con posicion abierta, segun el enunciado).
    cooldown_counter = m  # inicializado "libre" para poder entrar desde el principio

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            # condicion de dormancia: cuenta tambien barras con posicion abierta
            cooldown_counter = 0

            exit_now = False
            # (a) stop de nivel
            if not np.isnan(atr60[i]) and not np.isnan(nivel_e):
                stop_level = nivel_e - C * atr60[i]
                if close[i] < stop_level:
                    exit_now = True
            # (b) tiempo maximo
            if bars_in_trade >= hold_bars:
                exit_now = True

            if pending_exit or exit_now:
                if hour[i] == 0:
                    # no se puede operar en la barra de 00:00: se difiere
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    bars_in_trade = 0
                    nivel_e = np.nan
                    cooldown_counter = 0
            continue
        else:
            # fuera de posicion: cooldown_counter cuenta barras desde el
            # ultimo evento relevante (ruptura o fin de dormancia)
            if cond_breakout[i]:
                # revisa si las m barras anteriores (incluyendo tiempo con
                # posicion abierta) tuvieron una ruptura; usamos cooldown_counter
                if cooldown_counter >= m and entry_hour_ok[i]:
                    entries[i] = True
                    in_position = True
                    nivel_e = techo_j[i]
                    bars_in_trade = 0
                    cooldown_counter = 0
                else:
                    cooldown_counter = 0
            else:
                if cooldown_counter < m:
                    cooldown_counter += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s