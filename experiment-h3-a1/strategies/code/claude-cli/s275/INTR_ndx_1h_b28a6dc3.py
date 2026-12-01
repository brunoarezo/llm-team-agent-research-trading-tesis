import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (0.3, 2.5, "float"),
    "reg_max": (1.2, 3.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (4, 20, "int"),
}


def _session_ref_close(df):
    # Cierre de referencia: último cierre registrado durante el horario de
    # contado estadounidense (13:30-20:00 UTC aprox, 9:30-16:00 ET), propagado
    # hacia adelante hasta la siguiente barra de contado. Solo usa información
    # ya conocida en cada barra (ffill, sin mirar al futuro).
    idx = df.index
    try:
        hours = idx.hour
    except AttributeError:
        hours = pd.Index(idx).hour

    is_cash = (hours >= 14) & (hours < 21)
    cash_close = df["close"].where(is_cash)
    ref_close = cash_close.ffill()
    return ref_close, is_cash


def indicators(df, k_atr, reg_max, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(14, min_periods=14).mean()
    atr_avg20 = atr.rolling(20, min_periods=20).mean()

    ref_close, is_cash = _session_ref_close(df)

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    displacement = ref_close - close  # positivo si close está por debajo de ref_close
    displacement_atr = displacement / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_avg20": atr_avg20,
            "ref_close": ref_close,
            "is_cash_session": is_cash.astype(int),
            "close_pos_in_range": close_pos_in_range,
            "displacement_atr": displacement_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_atr, reg_max, stop_atr, hold_max):
    ind = indicators(df, k_atr, reg_max, stop_atr, hold_max)

    close = df["close"]
    n = len(df)

    is_cash = ind["is_cash_session"].astype(bool)
    is_night = ~is_cash

    cond_displacement = ind["displacement_atr"] > k_atr
    cond_absorption = ind["close_pos_in_range"] > 0.5
    cond_regime_ok = ind["atr"] < (reg_max * ind["atr_avg20"])

    setup = is_night & cond_displacement & cond_absorption & cond_regime_ok
    setup = setup.fillna(False)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    ref_close_arr = ind["ref_close"].to_numpy()
    is_cash_arr = is_cash.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    setup_arr = setup.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            # (a) recupera el cierre de referencia de la sesión de contado
            if not np.isnan(ref_close_arr[i]) and close_arr[i] >= ref_close_arr[i]:
                exit_now = True

            # (b) apertura de la sesión de contado (barra ya dentro del horario cash)
            if is_cash_arr[i]:
                exit_now = True

            # (c) tiempo máximo en la posición
            if bars_held >= hold_max:
                exit_now = True

            # (d) stop de protección
            if not np.isnan(stop_price) and close_arr[i] <= stop_price:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
        else:
            # La señal se detecta con la barra i-1 ya cerrada; se entra en la
            # apertura de la barra i (esta misma barra, usando su open).
            if i > 0 and setup_arr[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = df["open"].iloc[i]
                ref_atr = atr_arr[i - 1]
                if np.isnan(ref_atr):
                    ref_atr = 0.0
                stop_price = entry_price - stop_atr * ref_atr

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits