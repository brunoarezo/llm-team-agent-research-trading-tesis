import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_tarde": (3, 8, "int"),
    "caida_manana_bps": (10, 120, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_bps": (30, 180, "float"),
}


def _session_ids(df):
    dates = df.index.normalize()
    return dates


def indicators(df, hora_tarde, caida_manana_bps, hold_bars, stop_bps):
    hours = df.index.hour
    dates = _session_ids(df)

    df_tmp = pd.DataFrame(index=df.index)
    df_tmp["session"] = dates
    df_tmp["hour"] = hours
    df_tmp["open"] = df["open"]
    df_tmp["high"] = df["high"]
    df_tmp["low"] = df["low"]
    df_tmp["close"] = df["close"]

    n = len(df)
    open_dia = np.full(n, np.nan)
    high_manana = np.full(n, np.nan)
    low_manana = np.full(n, np.nan)
    close_manana = np.full(n, np.nan)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    hours_arr = hours.values
    sessions = dates.values

    cur_session = None
    day_open = np.nan
    morning_high = -np.inf
    morning_low = np.inf
    last_morning_close = np.nan

    for i in range(n):
        s = sessions[i]
        h = hours_arr[i]
        if s != cur_session:
            cur_session = s
            day_open = opens[i]
            morning_high = -np.inf
            morning_low = np.inf
            last_morning_close = np.nan

        # Valores "hasta antes de esta barra" (solo barras ya cerradas previas de hoy)
        open_dia[i] = day_open
        high_manana[i] = morning_high if morning_high != -np.inf else np.nan
        low_manana[i] = morning_low if morning_low != np.inf else np.nan
        close_manana[i] = last_morning_close

        # Actualizar acumulados de la mañana SOLO si esta barra es anterior a hora_tarde
        if h < hora_tarde:
            morning_high = max(morning_high, highs[i])
            morning_low = min(morning_low, lows[i])
            last_morning_close = closes[i]

    df_tmp["open_dia"] = open_dia
    df_tmp["high_manana"] = high_manana
    df_tmp["low_manana"] = low_manana
    df_tmp["close_manana"] = close_manana

    ret_manana_bps = (df_tmp["close_manana"] - df_tmp["open_dia"]) / df_tmp["open_dia"] * 10000.0
    rango_manana = df_tmp["high_manana"] - df_tmp["low_manana"]
    pos_en_rango = (df_tmp["close_manana"] - df_tmp["low_manana"]) / rango_manana.replace(0, np.nan)

    df_tmp["ret_manana_bps"] = ret_manana_bps
    df_tmp["pos_en_rango"] = pos_en_rango

    return df_tmp[["open_dia", "high_manana", "low_manana", "close_manana",
                    "ret_manana_bps", "pos_en_rango"]]


def generate_signals(df, hora_tarde, caida_manana_bps, hold_bars, stop_bps):
    ind = indicators(df, hora_tarde, caida_manana_bps, hold_bars, stop_bps)
    hours = df.index.hour

    es_barra_tarde = hours == hora_tarde

    cond_caida = ind["ret_manana_bps"] < (-caida_manana_bps)
    cond_tercio_bajo = ind["pos_en_rango"] <= (1.0 / 3.0)

    entries = es_barra_tarde & cond_caida & cond_tercio_bajo
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    closes = df["close"].values
    high_manana = ind["high_manana"].values

    entry_idx_list = np.where(entries.values)[0]
    in_position = False
    entry_price = np.nan
    entry_pos = -1
    bars_held = 0

    entry_set = set(entry_idx_list.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                entry_price = closes[i]
                entry_pos = i
                bars_held = 0
            continue

        bars_held += 1
        c = closes[i]
        hm = high_manana[i]

        cond_tiempo = bars_held >= hold_bars
        cond_reversion = (not np.isnan(hm)) and (c > hm)
        stop_price = entry_price * (1 - stop_bps / 10000.0)
        cond_stop = c < stop_price

        if cond_tiempo or cond_reversion or cond_stop:
            exits.iloc[i] = True
            in_position = False
            entry_price = np.nan
            entry_pos = -1
            bars_held = 0

    return entries, exits