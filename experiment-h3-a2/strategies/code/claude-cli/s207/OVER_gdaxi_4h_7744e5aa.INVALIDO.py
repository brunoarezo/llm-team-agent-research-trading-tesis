import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (20, 100, "int"),
    "atr_n": (5, 30, "int"),
    "max_run": (0.5, 3.0, "float"),
    "hold_max": (2, 10, "int"),
    "solo_viernes": (0, 1, "int"),
}


def indicators(df, sma_n, atr_n, max_run, hold_max, solo_viernes):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- Regimen ---
    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    close_over_sma = close - sma

    # --- Rango verdadero / ATR (solo pasado: close.shift(1)) ---
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    tr_ratio = tr / atr

    # --- Propiedades propias de cada barra (no dependen de otras filas) ---
    idx = df.index
    hours = pd.Series(idx.hour, index=idx).astype(float)
    dows = pd.Series(idx.dayofweek, index=idx).astype(float)
    dates = pd.Series(idx.date, index=idx)
    iso = idx.isocalendar()
    week_key = pd.Series(
        iso["year"].to_numpy().astype(float) * 100.0 + iso["week"].to_numpy().astype(float),
        index=idx,
    )

    # --- Deteccion causal de "primera barra del dia/semana" (solo compara con el pasado) ---
    prev_date = dates.shift(1)
    is_first_of_day = (dates != prev_date).astype(float)

    prev_week = week_key.shift(1)
    is_new_week = (week_key != prev_week).astype(float)

    # --- Aprendizaje causal de la "hora de cierre" y "dia de cierre" tipicos,
    #     usando exclusivamente la barra anterior (pasado) y relleno hacia
    #     adelante (ffill), nunca informacion de barras futuras. ---
    prev_hour = hours.shift(1)
    last_hour_of_prev_day = pd.Series(
        np.where(is_first_of_day > 0.5, prev_hour, np.nan), index=idx
    )
    known_last_hour = last_hour_of_prev_day.ffill()

    prev_dow = dows.shift(1)
    last_dow_of_prev_week = pd.Series(
        np.where(is_new_week > 0.5, prev_dow, np.nan), index=idx
    )
    known_last_dow = last_dow_of_prev_week.ffill()

    is_last_of_day = ((hours == known_last_hour) & known_last_hour.notna()).astype(float)
    is_last_of_week = (
        (is_last_of_day > 0.5) & (dows == known_last_dow) & known_last_dow.notna()
    ).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "close_over_sma": close_over_sma,
            "tr": tr,
            "atr": atr,
            "tr_ratio": tr_ratio,
            "hours": hours,
            "dows": dows,
            "known_last_hour": known_last_hour,
            "known_last_dow": known_last_dow,
            "is_first_of_day": is_first_of_day,
            "is_last_of_day": is_last_of_day,
            "is_last_of_week": is_last_of_week,
        },
        index=idx,
    )
    return out


def generate_signals(df, sma_n, atr_n, max_run, hold_max, solo_viernes):
    ind = indicators(df, sma_n, atr_n, max_run, hold_max, solo_viernes)
    close = df["close"]

    regime_ok = close > ind["sma"]
    range_ok = ind["tr"] <= (max_run * ind["atr"])

    weekend_only = solo_viernes >= 1
    if weekend_only:
        close_bar = ind["is_last_of_week"] > 0.5
    else:
        close_bar = ind["is_last_of_day"] > 0.5

    entries_raw = (regime_ok & range_ok & close_bar).fillna(False).to_numpy()
    exit_signal_raw = (ind["is_first_of_day"] > 0.5).to_numpy()

    n = len(df)
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    hm = int(hold_max)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_signal_raw[i] or bars_since_entry >= hm:
                final_exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entries_raw[i]:
                final_entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)
    return entries, exits