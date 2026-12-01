import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_inicio": (0, 1, "int"),
    "n_ma": (10, 60, "int"),
    "umbral_caida": (0.5, 6.0, "float"),
    "k_stop": (1.0, 4.0, "float"),
    "hold_dias": (1, 4, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def _weekday(index):
    return index.dayofweek.astype(int)


def _prev_friday_close_return(df):
    # Retorno de la semana previa completa: cierre de viernes a cierre de viernes,
    # calculado solo con información ya cerrada (última barra de cada viernes).
    idx = df.index
    is_friday = _weekday(idx) == 4
    week = _week_id(idx)

    friday_close = pd.Series(np.where(is_friday, df["close"].values, np.nan), index=idx)
    # último cierre de viernes por semana, propagado hacia adelante (ffill),
    # sin usar información futura: al llegar a una barra, solo conocemos
    # los viernes ya transcurridos.
    friday_close_ffill = friday_close.ffill()

    # Construimos, por semana, el valor del "cierre de viernes de esa semana"
    # una vez que ya ocurrió (dentro de esa misma semana en adelante) y el de
    # la semana anterior (antes de que ocurra el viernes de la semana actual).
    df_week = pd.DataFrame({"week": week, "friday_close_ffill": friday_close_ffill}, index=idx)
    last_friday_per_week = df_week.groupby("week")["friday_close_ffill"].last()

    week_series = pd.Series(week, index=idx)
    # cierre de viernes de la semana anterior a la semana actual
    prev_week_friday_close = week_series.map(
        lambda w: last_friday_per_week.get(w - 1, np.nan)
    )
    # cierre de viernes de dos semanas antes de la semana actual
    prev2_week_friday_close = week_series.map(
        lambda w: last_friday_per_week.get(w - 2, np.nan)
    )

    prev_week_return = (prev_week_friday_close - prev2_week_friday_close) / prev2_week_friday_close
    return prev_week_return


def indicators(df, dia_inicio, n_ma, umbral_caida, k_stop, hold_dias):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_ma, min_periods=n_ma).mean()

    prev_week_return = _prev_friday_close_return(df)

    weekday = pd.Series(_weekday(df.index), index=df.index)
    dia_ini = dia_inicio % 5  # 0=lunes, 1=martes (limitado a días hábiles)
    dia_fin = (dia_ini + 1) % 7

    en_bloque = (weekday == dia_ini) | (weekday == dia_fin)

    trend_ok = close.shift(1) > ma.shift(1)
    week_ok = prev_week_return > -umbral_caida / 100.0

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["prev_week_return_pct"] = prev_week_return * 100.0
    out["weekday"] = weekday
    out["en_bloque"] = en_bloque.astype(float)
    out["trend_ok"] = trend_ok.astype(float)
    out["week_ok"] = week_ok.astype(float)
    return out


def generate_signals(df, dia_inicio, n_ma, umbral_caida, k_stop, hold_dias):
    close = df["close"]
    ind = indicators(df, dia_inicio, n_ma, umbral_caida, k_stop, hold_dias)

    weekday = ind["weekday"]
    dia_ini = dia_inicio % 5
    dia_fin = (dia_ini + 1) % 7

    en_bloque = weekday == dia_ini  # solo el primer día del bloque dispara entrada
    trend_ok = ind["trend_ok"] > 0.5
    week_ok = ind["week_ok"] > 0.5

    week_id = _week_id(df.index)
    week_series = pd.Series(week_id, index=df.index)

    # una sola entrada por semana: primera barra del día de inicio del bloque
    es_primer_bloque = en_bloque & (weekday != weekday.shift(1))
    entry_raw = es_primer_bloque & trend_ok & week_ok

    dup_week = week_series.duplicated() & entry_raw
    entries = entry_raw & (~dup_week.reindex(entry_raw.index, fill_value=False))
    # evitar múltiples entradas la misma semana (por si hay más de una barra
    # que cumpla la condición de "primer bloque" debido a datos faltantes)
    entries = entries & (~week_series.duplicated(keep="first") | entry_raw)
    seen_weeks = set()
    entries_list = []
    for w, e in zip(week_series.values, entry_raw.values):
        if e and w not in seen_weeks:
            entries_list.append(True)
            seen_weeks.add(w)
        else:
            entries_list.append(False)
    entries = pd.Series(entries_list, index=df.index)

    n = len(df)
    bars_per_day = 6  # 24h / 4h
    hold_bars = int(hold_dias * bars_per_day)

    exits = pd.Series(False, index=df.index)
    entry_price = np.nan
    atr_at_entry = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.values
    close_arr = close.values
    atr_arr = ind["atr"].values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - k_stop * atr_at_entry
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            hit_calendar = bars_in_trade >= hold_bars
            if hit_stop or hit_calendar:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan
                bars_in_trade = 0

        if entries_arr[i] and not in_position:
            in_position = True
            entry_price = close_arr[i]
            atr_at_entry = atr_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits