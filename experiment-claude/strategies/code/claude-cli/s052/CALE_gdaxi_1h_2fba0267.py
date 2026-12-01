import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (100, 300, "int"),
    "atr_period": (20, 80, "int"),
    "atr_mult": (0.8, 2.5, "float"),
    "hold_bars": (16, 48, "int"),
    "entry_hour": (6, 10, "int"),
}


def indicators(df, sma_period, atr_period, atr_mult, hold_bars, entry_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_period, min_periods=sma_period).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["trend_up"] = (close > sma).astype(int)
    out["weekday"] = weekday
    out["hour"] = hour
    out["stop_distance"] = atr * atr_mult
    return out


def generate_signals(df, sma_period, atr_period, atr_mult, hold_bars, entry_hour):
    close = df["close"]
    low = df["low"]
    ind = indicators(df, sma_period, atr_period, atr_mult, hold_bars, entry_hour)

    sma = ind["sma"]
    atr = ind["atr"]
    weekday = ind["weekday"]
    hour = ind["hour"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_monday_slot = (weekday == 0) & (hour == entry_hour)

    # Determinar, para cada semana, cual es la primera barra habil disponible
    # en la ventana horaria objetivo (lunes si existe, si no el primer dia
    # habil de esa semana), usando solo informacion ya conocida hasta esa
    # barra (no se mira hacia adelante en el tiempo, solo se agrupa por
    # semana calendario, que es informacion de la propia marca temporal).
    iso_year = pd.Series(df.index.isocalendar().year.values, index=df.index)
    iso_week = pd.Series(df.index.isocalendar().week.values, index=df.index)
    week_key = iso_year.astype(str) + "-" + iso_week.astype(str)

    candidate_mask = hour == entry_hour
    # Dentro de cada semana, la primera barra en la ventana horaria objetivo
    # (independientemente del dia) actua como sustituto valido si no hay
    # barra de lunes; esto se resuelve barra a barra sin usar datos futuros
    # porque solo dependemos de si ya vimos o no una entrada esa semana.
    seen_entry_this_week = {}

    valid_price = close.notna() & sma.notna() & atr.notna()

    entry_active = False
    stop_level = np.nan
    bars_in_trade = 0

    close_arr = close.values
    low_arr = low.values
    sma_arr = sma.values
    stop_dist_arr = ind["stop_distance"].values
    hour_arr = hour.values
    wkey_arr = week_key.values
    cand_arr = candidate_mask.values
    valid_arr = valid_price.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    week_has_entry = {}

    for i in range(n):
        wk = wkey_arr[i]

        if entry_active:
            bars_in_trade += 1
            hit_stop = low_arr[i] <= stop_level
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                entry_active = False
                stop_level = np.nan
                bars_in_trade = 0
            continue

        if cand_arr[i] and valid_arr[i] and not week_has_entry.get(wk, False):
            # Confirmar tendencia alcista con SMA de largo plazo
            if close_arr[i] > sma_arr[i]:
                entries_arr[i] = True
                entry_active = True
                stop_level = close_arr[i] - stop_dist_arr[i]
                bars_in_trade = 0
            week_has_entry[wk] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits