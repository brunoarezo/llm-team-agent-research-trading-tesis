import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (5, 30, "int"),
    "ma_largo": (30, 150, "int"),
    "k_caida": (0.8, 3.0, "float"),
    "hold_max": (3, 20, "int"),
    "k_stop": (0.5, 3.0, "float"),
}


def indicators(df, n_look, ma_largo, k_caida, hold_max, k_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = (high - low)
    atr = tr.rolling(40, min_periods=40).mean().shift(1)

    roll_max_close = close.rolling(n_look, min_periods=n_look).max()
    caida = (roll_max_close - close) / atr

    ma = close.rolling(ma_largo, min_periods=ma_largo).mean()

    midpoint = (high + low) / 2.0
    lower_low = low < low.shift(1)
    close_above_mid = close > midpoint
    reversion_signal = (lower_low & close_above_mid).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["roll_max_close"] = roll_max_close
    out["caida"] = caida
    out["ma_largo"] = ma
    out["midpoint"] = midpoint
    out["reversion_signal"] = reversion_signal
    out["tendencia_viva"] = (close > ma).astype(float)

    return out


def generate_signals(df, n_look, ma_largo, k_caida, hold_max, k_stop):
    close = df["close"]
    ind = indicators(df, n_look, ma_largo, k_caida, hold_max, k_stop)

    atr = ind["atr"]
    caida = ind["caida"]
    ma = ind["ma_largo"]
    reversion_signal = ind["reversion_signal"] > 0.5

    valid = atr.notna() & ma.notna() & caida.notna()

    cond_caida = caida >= k_caida
    cond_tendencia = close > ma
    cond_reversion = reversion_signal

    raw_entry = valid & cond_caida & cond_tendencia & cond_reversion

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Identificar fin de sesión del día (cambio de fecha calendario)
    dates = df.index.normalize()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    target_max_close = np.nan
    entry_date = None
    forced_exit_date = None

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
                entry_atr = atr.iloc[i]
                target_max_close = ind["roll_max_close"].iloc[i]
                entry_date = dates[i]
                # fecha límite: último día permitido es el día siguiente a la entrada
                continue
        else:
            bars_held = i - entry_idx
            price_now = close.iloc[i]

            cond_recupera = price_now >= target_max_close
            cond_hold = bars_held >= hold_max
            cond_stop = price_now < (entry_price - k_stop * entry_atr)

            # cierre forzado: última barra de la sesion del dia siguiente como maximo
            is_last_bar_of_day = (i == n - 1) or (dates[i + 1] != dates[i])
            days_elapsed = 0
            if entry_date is not None:
                # número de dias calendario distintos transcurridos
                days_elapsed = (dates[i].normalize() - entry_date.normalize()).days

            cond_forzado = is_last_bar_of_day and days_elapsed >= 1

            if cond_recupera or cond_hold or cond_stop or cond_forzado:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                target_max_close = np.nan
                entry_date = None

    return entries, exits