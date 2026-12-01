import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 12, "int"),
    "umbral_lunes": (0.001, 0.010, "float"),
    "hold_bars": (4, 24, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_entrada, umbral_lunes, hold_bars, stop_atr):
    idx = df.index
    dow = idx.dayofweek  # Monday=0, Tuesday=1, ..., Friday=4
    hour = idx.hour

    close = df["close"]

    # Cierre de cada barra "de las 22 UTC" (o la más cercana <=22 disponible en el día),
    # tomado únicamente de barras ya cerradas hasta el momento (no futuro).
    is_close_hour = (hour <= 22)
    # marcamos, para cada día, el último cierre disponible hasta 22h (inclusive)
    day_key = idx.normalize()
    tmp = pd.DataFrame({"close": close, "day": day_key, "hour": hour}, index=idx)

    # último close de cada día con hour<=22, expandido y sólo conocido al final del día
    daily_last = tmp[tmp["hour"] <= 22].groupby("day")["close"].last()

    # Serie por fila: cierre "oficial 22h" del día en curso, solo disponible una vez
    # que esa barra ya ocurrió (evita mirar hacia adelante dentro del mismo día).
    close_22 = tmp.apply(
        lambda row: row["close"] if row["hour"] == 22 else np.nan, axis=1
    )
    close_22 = pd.Series(close_22.values, index=idx)
    # forward-fill SOLO con datos pasados (ffill es válido: usa el último valor conocido)
    close_22_known = close_22.ffill()

    # Para cada barra, buscamos el cierre-22 del lunes y del viernes previo,
    # tomando el ÚLTIMO valor conocido (ffill), lo que garantiza que solo se usa
    # información ya publicada al momento de la barra actual.
    is_monday = dow == 0
    is_friday = dow == 4

    monday_close = pd.Series(np.where(is_monday, close_22_known, np.nan), index=idx)
    monday_close = monday_close.ffill()

    friday_close = pd.Series(np.where(is_friday, close_22_known, np.nan), index=idx)
    friday_close = friday_close.ffill()

    monday_day = pd.Series(np.where(is_monday, day_key, np.datetime64("NaT")), index=idx)
    monday_day = monday_day.ffill()
    friday_day = pd.Series(np.where(is_friday, day_key, np.datetime64("NaT")), index=idx)
    friday_day = friday_day.ffill()

    monday_return = (monday_close - friday_close) / friday_close

    # ATR(24) usando solo datos pasados (rolling estándar, sin center)
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(index=idx)
    out["monday_return"] = monday_return
    out["monday_day"] = monday_day
    out["friday_day"] = friday_day
    out["atr"] = atr
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, umbral_lunes, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, umbral_lunes, hold_bars, stop_atr)
    idx = df.index
    n = len(df)

    dow = ind["dow"].values
    hour = ind["hour"].values
    monday_return = ind["monday_return"].values
    monday_day = ind["monday_day"].values
    day_key = idx.normalize()

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    is_tuesday = dow == 1
    valid_return = ~pd.isna(monday_return)

    # El lunes usado debe ser el lunes inmediatamente anterior a esta barra
    # (evita usar datos del lunes vigente actual o un lunes demasiado viejo:
    # exigimos que la diferencia en días calendario esté entre 1 y 3).
    diff_days = (day_key.values - monday_day).astype("timedelta64[D]").astype(float)
    monday_is_recent = (diff_days >= 1) & (diff_days <= 3)

    candidate = (
        is_tuesday
        & (hour >= hora_entrada)
        & valid_return
        & monday_is_recent
        & (monday_return < -umbral_lunes)
    )

    # Solo la PRIMERA barra del martes que cumple hora>=hora_entrada dispara entrada
    cand_series = pd.Series(candidate, index=idx)
    tuesday_day = pd.Series(np.where(is_tuesday, day_key, np.datetime64("NaT")), index=idx)

    entry_mask = np.zeros(n, dtype=bool)
    fired_for_day = {}
    tuesday_day_vals = tuesday_day.values
    cand_vals = cand_series.values

    stop_price = np.full(n, np.nan)
    atr_vals = ind["atr"].values
    close_vals = df["close"].values

    position_open = False
    entry_idx = -1
    entry_stop = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not position_open:
            td = tuesday_day_vals[i]
            if cand_vals[i] and not pd.isna(td):
                already = fired_for_day.get(td, False)
                if not already:
                    if not np.isnan(atr_vals[i]):
                        entries_arr[i] = True
                        fired_for_day[td] = True
                        position_open = True
                        entry_idx = i
                        entry_stop = close_vals[i] - stop_atr * atr_vals[i]
        else:
            bars_held = i - entry_idx
            hit_stop = df["low"].values[i] <= entry_stop
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                position_open = False
                entry_idx = -1
                entry_stop = np.nan

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits