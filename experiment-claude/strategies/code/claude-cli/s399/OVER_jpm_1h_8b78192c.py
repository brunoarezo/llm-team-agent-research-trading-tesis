import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.005, 0.05, "float"),
    "atr_lookback": (5, 30, "int"),
    "pct_vol": (0.5, 0.95, "float"),
    "hold_bars": (1, 5, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _day_codes(index):
    # Codigo entero creciente por dia calendario, usando solo la fecha propia
    # de cada barra (no requiere mirar barras futuras).
    dates = index.normalize() if hasattr(index, "normalize") else index
    codes, _ = pd.factorize(pd.Series(dates.date, index=index), sort=True)
    return pd.Series(codes, index=index)


def indicators(df, umbral_ret, atr_lookback, pct_vol, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    idx = df.index

    day_key = _day_codes(idx)
    hour = pd.Series(idx.hour, index=idx)

    # --- True Range / ATR (solo usa close previo, sin mirar el futuro) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()

    # Percentil del ATR actual dentro de su propia historia de 250 barras
    # (ventana estrictamente trailing, incluye la barra actual).
    atr_pct_rank = atr.rolling(250, min_periods=max(20, atr_lookback)).apply(
        lambda w: (w <= w[-1]).mean() if len(w) > 0 and not np.isnan(w[-1]) else np.nan,
        raw=True,
    )

    # --- Apertura/retorno de la sesion en curso ---
    # transform('first') solo propaga el valor de la PRIMERA barra del dia,
    # que siempre ocurre antes (o es) la barra actual: no hay informacion futura.
    day_open = open_.groupby(day_key).transform("first")
    session_return = close / day_open - 1.0

    # --- Posicion del cierre dentro del rango de la barra ---
    rng = (high - low)
    close_pos_in_range = np.where(rng > 0, (close - low) / rng.replace(0, np.nan), 1.0)
    close_pos_in_range = pd.Series(close_pos_in_range, index=idx).fillna(1.0)

    # --- Deteccion de la ultima barra de la sesion, SIN mirar barras futuras ---
    # Para cada dia D, la hora esperada de cierre se toma de la ULTIMA hora
    # observada en el dia D-1 (ya totalmente transcurrido). Nunca se usa la
    # propia hora maxima del dia D para decidir sobre el dia D.
    last_hour_per_day = hour.groupby(day_key).max()
    last_hour_per_day = last_hour_per_day.sort_index()
    expected_hour_per_day = last_hour_per_day.shift(1)  # dia D ve el cierre del dia D-1
    expected_hour = day_key.map(expected_hour_per_day)
    is_last_of_day = (hour == expected_hour).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct_rank": atr_pct_rank,
            "session_return": session_return,
            "close_pos_in_range": close_pos_in_range,
            "is_last_of_day": is_last_of_day,
            "day_key": day_key.astype(float),
            "expected_close_hour": expected_hour.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral_ret, atr_lookback, pct_vol, hold_bars, stop_atr):
    ind = indicators(df, umbral_ret, atr_lookback, pct_vol, hold_bars, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_last_of_day = ind["is_last_of_day"].fillna(0.0).to_numpy().astype(bool)
    atr_vals = ind["atr"].to_numpy()
    atr_pct_rank = ind["atr_pct_rank"].to_numpy()
    session_return = ind["session_return"].to_numpy()
    close_pos = ind["close_pos_in_range"].to_numpy()
    day_keys = ind["day_key"].to_numpy()
    closes = df["close"].to_numpy()

    valid = (
        ~np.isnan(atr_vals)
        & ~np.isnan(atr_pct_rank)
        & ~np.isnan(session_return)
        & ~np.isnan(day_keys)
    )

    entry_signal_raw = (
        is_last_of_day
        & valid
        & (np.abs(session_return) <= umbral_ret)
        & (atr_pct_rank <= pct_vol)
        & (close_pos >= 0.25)
    )

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_day = None
    new_day_started = False
    bars_since_new_day_open = 0

    for i in range(n):
        if in_position:
            if (not new_day_started) and (day_keys[i] != entry_day) and not np.isnan(day_keys[i]):
                new_day_started = True
                bars_since_new_day_open = 0

            if new_day_started:
                bars_since_new_day_open += 1

            stop_price = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(entry_atr)) and (closes[i] <= stop_price)

            last_bar_new_day = bool(is_last_of_day[i]) and new_day_started

            reached_hold = new_day_started and (bars_since_new_day_open >= hold_bars)

            if hit_stop or reached_hold or last_bar_new_day:
                exits.iloc[i] = True
                in_position = False
                new_day_started = False
                bars_since_new_day_open = 0
                entry_price = np.nan
                entry_atr = np.nan
                entry_day = None
        else:
            if entry_signal_raw[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = closes[i]
                entry_atr = atr_vals[i]
                entry_day = day_keys[i]
                new_day_started = False
                bars_since_new_day_open = 0

    return entries, exits