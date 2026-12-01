import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "k_sigma": (0.5, 4.0, "float"),
    "mult_rango": (1.0, 4.0, "float"),
    "hold_bars": (1, 48, "int"),
    "stop_k": (0.5, 4.0, "float"),
}

# Ancho fijo (horas) de la ventana de madrugada entre cierre americano y
# apertura asiática en días hábiles: 21:00, 22:00, 23:00 y 00:00 UTC.
_ANCHO_MADRUGADA = 4


def _low_liquidity_window(index):
    dow = index.dayofweek
    hour = index.hour
    is_weekend = dow >= 5
    is_weekday_predawn = (~is_weekend) & ((hour >= 21) | (hour < (21 + _ANCHO_MADRUGADA) % 24))
    return is_weekend | is_weekday_predawn


def indicators(df, vol_window, k_sigma, mult_rango, hold_bars, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    sigma = ret.rolling(vol_window, min_periods=vol_window).std()
    rng = high - low
    median_rng = rng.rolling(vol_window, min_periods=vol_window).median()
    low_liq_window = _low_liquidity_window(df.index).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["rng"] = rng
    out["median_rng"] = median_rng
    out["low_liq_window"] = low_liq_window
    out["drop_threshold"] = -k_sigma * sigma
    out["range_threshold"] = mult_rango * median_rng
    out["stop_level"] = low - stop_k * sigma
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, vol_window, k_sigma, mult_rango, hold_bars, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    ret = close.pct_change()
    sigma = ret.rolling(vol_window, min_periods=vol_window).std()
    rng = high - low
    median_rng = rng.rolling(vol_window, min_periods=vol_window).median()
    low_liq_window = _low_liquidity_window(df.index)

    # Condiciones evaluadas al cierre de la barra t, usando solo datos de
    # t-1 (desplazados) y de la propia barra t ya cerrada. Sin fuga futura.
    cond1 = low_liq_window.shift(1).fillna(False)
    cond2 = ret.shift(1) < (-k_sigma * sigma.shift(1))
    cond3 = rng.shift(1) > (mult_rango * median_rng.shift(1))
    cond4 = low >= low.shift(1)
    cond5 = volume <= volume.shift(1)

    entries_raw = (cond1 & cond2 & cond3 & cond4 & cond5).fillna(False).to_numpy()

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    sigma_vals = sigma.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    close_t_minus2 = np.nan   # cierre de t-2 relativo a la barra de entrada t
    low_t_minus1 = np.nan     # mínimo de t-1 relativo a la barra de entrada t
    sigma_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw[i] and i >= 2 and not np.isnan(sigma_vals[i - 1]):
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                close_t_minus2 = close_vals[i - 2]
                low_t_minus1 = low_vals[i - 1]
                sigma_at_entry = sigma_vals[i - 1]
        else:
            bars_in_trade += 1
            recovered = close_vals[i] > close_t_minus2
            invalidated = (not np.isnan(sigma_at_entry)) and (
                close_vals[i] < (low_t_minus1 - stop_k * sigma_at_entry)
            )
            timed_out = bars_in_trade >= hold_bars

            if recovered or invalidated or timed_out:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                close_t_minus2 = np.nan
                low_t_minus1 = np.nan
                sigma_at_entry = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits