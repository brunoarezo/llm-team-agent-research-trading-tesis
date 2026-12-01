import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (12, 20, "int"),
    "m": (2, 4, "int"),
    "h": (3, 6, "int"),
}


def indicators(df, w, m, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(50).mean()

    # S = min low de las w barras anteriores a t (sin incluir t)
    S = low.shift(1).rolling(w).min()

    band_hi = S + 0.25 * atr

    n = len(df)
    low_arr = low.values
    S_arr = S.values
    band_hi_arr = band_hi.values
    m_obs_arr = np.full(n, np.nan)

    for t in range(n):
        s_val = S_arr[t]
        bh_val = band_hi_arr[t]
        if np.isnan(s_val) or np.isnan(bh_val):
            continue
        start = max(0, t - w)
        count = 0
        last_touch_idx = -10
        for i in range(start, t):
            lo = low_arr[i]
            if lo >= s_val and lo <= bh_val:
                if i - last_touch_idx >= 2:
                    count += 1
                    last_touch_idx = i
        m_obs_arr[t] = count

    m_obs = pd.Series(m_obs_arr, index=df.index)

    # Punto medio del rango de las barras t-w..t-1 (calculado en la entrada)
    window_high = high.shift(1).rolling(w).max()
    window_low = low.shift(1).rolling(w).min()
    midpoint = (window_high + window_low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["S"] = S
    out["band_hi"] = band_hi
    out["m_obs"] = m_obs
    out["midpoint"] = midpoint
    out["low_minus_S_atr"] = (low - S) / atr
    out["close_minus_S_atr"] = (close - S) / atr
    return out


def generate_signals(df, w, m, h):
    ind = indicators(df, w, m, h)
    close = df["close"]
    low = df["low"]
    high = df["high"]

    S = ind["S"]
    atr = ind["atr"]
    m_obs = ind["m_obs"]
    midpoint = ind["midpoint"]

    hour = pd.Series(df.index, index=df.index).apply(
        lambda x: x.hour if hasattr(x, "hour") else np.nan
    )
    not_midnight = hour != 0

    perforacion_real = low < (S - 0.10 * atr)
    quiebre_fallido = close > S
    toques_suficientes = m_obs >= m

    valid = S.notna() & atr.notna() & m_obs.notna()

    entries = (
        valid
        & not_midnight
        & toques_suficientes
        & perforacion_real
        & quiebre_fallido
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_arr = close.values
    S_arr = S.values
    atr_arr = atr.values
    midpoint_arr = midpoint.values
    hour_arr = hour.values
    entries_arr = entries.values

    in_position = False
    entry_idx = -1

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            target_reached = (
                not np.isnan(midpoint_arr[entry_idx])
                and close_arr[t] > midpoint_arr[entry_idx]
            )
            stop_hit = (
                not np.isnan(S_arr[entry_idx])
                and not np.isnan(atr_arr[entry_idx])
                and close_arr[t] < (S_arr[entry_idx] - 0.6 * atr_arr[entry_idx])
            )
            time_exit = bars_held >= h

            should_exit = target_reached or stop_hit or time_exit

            if should_exit:
                exit_t = t
                # Si la barra de liquidacion es la de 00:00, liquidar en la siguiente
                if not np.isnan(hour_arr[exit_t]) and hour_arr[exit_t] == 0:
                    if exit_t + 1 < n:
                        exit_t = exit_t + 1
                    else:
                        exit_t = t
                if exit_t < n:
                    exits.iloc[exit_t] = True
                in_position = False
                entry_idx = -1

        if (not in_position) and entries_arr[t]:
            in_position = True
            entry_idx = t

    return entries, exits