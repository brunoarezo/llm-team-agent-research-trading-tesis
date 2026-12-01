import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "racha_n": (2, 6, "int"),
    "d_k": (0.3, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
    "hora_ini": (6, 12, "int"),
    "dur_horas": (3.0, 8.0, "float"),
}


def indicators(df, racha_n, d_k, hold_bars, hora_ini, dur_horas):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Dirección de cada barra (solo usa datos de la propia barra ya cerrada)
    is_down = (close < open_)

    # Longitud de la racha bajista que termina en la barra actual
    # (usa shift(1), es decir comparación con la barra anterior: sin fuga futura)
    group_id = (is_down != is_down.shift(1)).cumsum()
    down_run_len = is_down.groupby(group_id).cumcount() + 1
    streak_down = down_run_len.where(is_down, 0).astype(float)

    # Todas las últimas racha_n barras (incluida la actual) son bajistas
    all_down_n = is_down.rolling(racha_n).sum() == racha_n

    # Volumen de tics: última barra (actual) vs primera barra de la racha (racha_n-1 barras atrás)
    vol_first_of_streak = volume.shift(racha_n - 1)
    vol_delta = volume - vol_first_of_streak  # negativo => volumen decreciente

    # Descenso acumulado dentro de la ventana de la racha
    cum_decline = open_.shift(racha_n - 1) - close

    # ATR de 15min sobre las últimas 50 barras, usando solo información pasada
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr50 = true_range.rolling(50, min_periods=50).mean()
    atr_prev = atr50.shift(1)  # ATR calculado con barras estrictamente anteriores

    # Filtro de sesión de contado: usa solo la marca de tiempo de la propia barra
    hour_frac = df.index.hour + df.index.minute / 60.0
    hora_fin = hora_ini + dur_horas
    in_session = (hour_frac >= hora_ini) & (hour_frac < hora_fin)
    # fin de sesión: la siguiente barra de 15min (calculado aritméticamente sobre
    # la propia marca de tiempo actual, no accede a filas futuras) ya no estaría en sesión
    next_hour_frac = hour_frac + 0.25
    is_session_end = in_session & (next_hour_frac >= hora_fin)

    threshold = d_k * atr_prev
    raw_entry = (
        in_session
        & all_down_n
        & (vol_delta < 0)
        & (cum_decline > threshold)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["streak_down"] = streak_down
    out["all_down_n"] = all_down_n.astype(float)
    out["vol_delta"] = vol_delta
    out["cum_decline"] = cum_decline
    out["atr_prev"] = atr_prev
    out["threshold"] = threshold
    out["hour_frac"] = hour_frac
    out["in_session"] = in_session.astype(float)
    out["is_session_end"] = is_session_end.astype(float)
    out["raw_entry"] = raw_entry.astype(float)
    return out


def generate_signals(df, racha_n, d_k, hold_bars, hora_ini, dur_horas):
    ind = indicators(df, racha_n, d_k, hold_bars, hora_ini, dur_horas)

    raw_entry = ind["raw_entry"].fillna(0).astype(bool).values
    session_end = ind["is_session_end"].fillna(0).astype(bool).values
    high = df["high"].values
    close = df["close"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar_high = np.nan
    bars_since_entry = 0

    for i in range(n):
        was_in_position = in_position

        if in_position:
            bars_since_entry += 1
            exit_now = (
                (close[i] > entry_bar_high)
                or (bars_since_entry >= hold_bars)
                or session_end[i]
            )
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_bar_high = np.nan
                bars_since_entry = 0

        if (not was_in_position) and raw_entry[i]:
            entries.iloc[i] = True
            in_position = True
            entry_bar_high = high[i]
            bars_since_entry = 0

    return entries, exits