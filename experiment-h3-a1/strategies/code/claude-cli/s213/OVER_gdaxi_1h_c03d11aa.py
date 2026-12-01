import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (20, 200, "int"),
    "hold_bars": (1, 6, "int"),
    "max_bars": (4, 24, "int"),
    "pos_close_frac": (0.60, 0.95, "float"),
}


def _sess_close_mask(idx):
    # Barra que cierra la sesión europea de contado (aprox. 17:00-17:59 CET/hora del feed).
    hours = idx.hour
    return (hours == 17)


def _sess_us_close_mask(idx):
    # Barra que cierra la sesión americana (aprox. 22:00 hora del feed europeo).
    hours = idx.hour
    return (hours == 22)


def _sess_open_mask(idx):
    # Primera barra de la sesión europea de contado (aprox. 09:00).
    hours = idx.hour
    return (hours == 9)


def indicators(df, ma_long, hold_bars, max_bars, pos_close_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()

    is_eu_close = pd.Series(_sess_close_mask(idx), index=idx)
    is_us_close = pd.Series(_sess_us_close_mask(idx), index=idx)
    is_eu_open = pd.Series(_sess_open_mask(idx), index=idx)

    # Última barra de cierre europeo conocida (ya cerrada) y última de cierre americano conocida,
    # propagadas hacia adelante sin usar información futura.
    eu_close_price = close.where(is_eu_close).ffill()
    us_close_price = close.where(is_us_close).ffill()

    # Retorno de la sesión americana previa = close_us_prev / close_eu_prev - 1.
    # Ambos valores son el último dato cerrado conocido en cada barra (no hay lookahead).
    us_session_return = (us_close_price / eu_close_price) - 1.0

    rng = (high - low)
    # posición relativa del cierre dentro de su propio rango de la barra (dato de la propia barra, ya cerrada)
    close_pos_in_range = (close - low) / rng.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["ma_long"] = ma
    out["us_session_return"] = us_session_return
    out["close_pos_in_range"] = close_pos_in_range
    out["is_eu_close_bar"] = is_eu_close.astype(int)
    out["is_eu_open_bar"] = is_eu_open.astype(int)
    return out


def generate_signals(df, ma_long, hold_bars, max_bars, pos_close_frac):
    close = df["close"]
    idx = df.index
    n = len(df)

    ind = indicators(df, ma_long, hold_bars, max_bars, pos_close_frac)
    ma = ind["ma_long"]
    us_ret = ind["us_session_return"]
    pos_in_range = ind["close_pos_in_range"]
    is_eu_close = ind["is_eu_close_bar"].astype(bool)
    is_eu_open = ind["is_eu_open_bar"].astype(bool)

    # Condición de entrada evaluada solo en la barra de cierre europeo (todo ya cerrado en ese instante).
    cond_us_positive = us_ret > 0
    cond_above_ma = close > ma
    cond_not_extreme = pos_in_range < pos_close_frac

    raw_entry_signal = is_eu_close & cond_us_positive & cond_above_ma & cond_not_extreme

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_bar_idx = -1
    # contador de barras de apertura europea vistas desde la entrada (para contar "primeras barras de la reapertura")
    eu_open_count_since_entry = 0

    is_eu_open_arr = is_eu_open.values
    raw_entry_arr = raw_entry_signal.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_open = i - entry_bar_idx
            if is_eu_open_arr[i]:
                eu_open_count_since_entry += 1

            forced_exit = bars_open >= max_bars
            timed_exit = (eu_open_count_since_entry >= hold_bars) and is_eu_open_arr[i]

            if forced_exit or timed_exit:
                exits_arr[i] = True
                in_position = False
                entry_bar_idx = -1
                eu_open_count_since_entry = 0
            continue

        # Solo se puede entrar si la señal cruda está activa en esta barra (cierre europeo)
        if raw_entry_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_bar_idx = i
            eu_open_count_since_entry = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits