import numpy as np
import pandas as pd

PARAM_SPACE = {
    "r_dec": (0.5, 1.3, "float"),
    "f": (0.1, 0.8, "float"),
    "n_media": (5, 50, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, r_dec, f, n_media, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rng = high - low
    rng_prev1 = rng.shift(1)
    rng_prev2 = rng.shift(2)

    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)
    close_prev3 = close.shift(3)

    # tres cierres bajistas consecutivos (barras t-2, t-1, t)
    bearish_t = close < close_prev1
    bearish_t1 = close_prev1 < close_prev2
    bearish_t2 = close_prev2 < close_prev3
    three_bearish = bearish_t & bearish_t1 & bearish_t2

    # rango decreciente barra a barra dentro de la secuencia de tres barras
    rng_dec_1 = rng_prev1 <= rng_prev2 * r_dec
    rng_dec_2 = rng <= rng_prev1 * r_dec
    range_decreasing = rng_dec_1 & rng_dec_2

    # posicion del cierre de la ultima barra respecto a su propio minimo
    close_pos = (close - low) / rng.replace(0.0, np.nan)

    # nivel de referencia para la salida: maximo de la primera barra de la secuencia
    first_bar_high = high.shift(2)

    # media movil usada para la salida por cruce alcista
    sma_exit = close.rolling(n_media, min_periods=n_media).mean()

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["rng_ratio_1"] = rng_prev1 / rng_prev2.replace(0.0, np.nan)
    out["rng_ratio_2"] = rng / rng_prev1.replace(0.0, np.nan)
    out["close_pos"] = close_pos
    out["three_bearish"] = three_bearish.astype(float)
    out["range_decreasing"] = range_decreasing.astype(float)
    out["first_bar_high"] = first_bar_high
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, r_dec, f, n_media, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rng = high - low
    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)
    close_prev3 = close.shift(3)

    # tres cierres bajistas consecutivos
    three_bearish = (close < close_prev1) & (close_prev1 < close_prev2) & (close_prev2 < close_prev3)

    # rango decreciente barra a barra en la secuencia
    range_decreasing = (rng.shift(1) <= rng.shift(2) * r_dec) & (rng <= rng.shift(1) * r_dec)

    # el cierre de la tercera barra queda por encima de su minimo al menos f * su rango
    close_pos = (close - low) / rng.replace(0.0, np.nan)
    exhaustion = close_pos >= f

    pattern_confirmed = (three_bearish & range_decreasing & exhaustion).fillna(False)

    # la entrada se ejecuta en la apertura de la barra siguiente a la confirmacion
    entries = pattern_confirmed.shift(1, fill_value=False)

    # nivel de salida por ruptura: maximo de la primera barra de la secuencia,
    # conocido en la barra de confirmacion y mantenido hasta la siguiente senal
    first_bar_high = high.shift(2)
    target_high = first_bar_high.where(pattern_confirmed)
    target_high_active = target_high.ffill()
    exit_breakout = (close > target_high_active).fillna(False)

    # salida por cruce alcista del cierre sobre su media movil
    sma_exit = close.rolling(n_media, min_periods=n_media).mean()
    exit_sma_cross = ((close > sma_exit) & (close_prev1 <= sma_exit.shift(1))).fillna(False)

    # salida por tiempo maximo en la posicion
    idx = np.arange(len(df))
    entry_positions = np.where(entries.values, idx, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = pd.Series(idx, index=df.index) - last_entry_idx
    exit_time = (bars_since_entry >= hold_bars).fillna(False)

    exits = (exit_breakout | exit_sma_cross | exit_time).fillna(False)

    return entries, exits