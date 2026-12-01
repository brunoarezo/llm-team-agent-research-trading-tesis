import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_bars": (15, 70, "int"),
    "pct_in": (0.03, 0.25, "float"),
    "down_bars": (2, 7, "int"),
    "down_min": (2, 6, "int"),
    "pct_out": (0.4, 0.8, "float"),
}


def indicators(df, look_bars, pct_in, down_bars, down_min, pct_out):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango sobre barras cerradas: excluye la barra actual con shift(1)
    roll_high = high.shift(1).rolling(look_bars).max()
    roll_low = low.shift(1).rolling(look_bars).min()
    rng = roll_high - roll_low

    pos = (close - roll_low) / rng.replace(0, np.nan)

    # Número de cierres a la baja en las últimas down_bars barras (barras cerradas, usando barra actual incluida como última cerrada en el momento de evaluar)
    close_down = (close.diff() < 0).astype(float)
    down = close_down.rolling(down_bars).sum()

    # Normalización del rango actual frente a su media móvil (vol_bars = look_bars, reutilizado para no añadir parámetro extra)
    vol_bars = look_bars
    rng_ma = rng.rolling(vol_bars).mean()
    rng_ratio = rng / rng_ma.replace(0, np.nan)

    # ATR(20) clásico sobre barras cerradas
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    out = pd.DataFrame({
        "rng": rng,
        "pos": pos,
        "down": down,
        "rng_ratio": rng_ratio,
        "atr20": atr20,
        "roll_low": roll_low,
        "roll_high": roll_high,
    }, index=df.index)
    return out


def generate_signals(df, look_bars, pct_in, down_bars, down_min, pct_out):
    ind = indicators(df, look_bars, pct_in, down_bars, down_min, pct_out)

    pos = ind["pos"]
    down = ind["down"]
    rng_ratio = ind["rng_ratio"]
    roll_low = ind["roll_low"]
    atr20 = ind["atr20"]
    close = df["close"]

    valid = pos.notna() & down.notna() & rng_ratio.notna() & atr20.notna()

    entries_raw = (
        (pos < pct_in)
        & (down >= down_min)
        & (rng_ratio < 2.0)
        & valid
    )

    # Nivel de stop fijo con el que se entró: roll_low de la barra de entrada menos 0.5*ATR20
    stop_level_at_entry = roll_low - 0.5 * atr20

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    current_stop = np.nan

    entries_arr = entries_raw.to_numpy()
    pos_arr = pos.to_numpy()
    stop_arr = stop_level_at_entry.to_numpy()
    close_arr = close.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
                current_stop = stop_arr[i]
        else:
            bars_in_trade += 1
            exit_now = False
            if not np.isnan(pos_arr[i]) and pos_arr[i] > pct_out:
                exit_now = True
            elif bars_in_trade >= max_hold_const:
                exit_now = True
            elif not np.isnan(current_stop) and close_arr[i] < current_stop:
                exit_now = True

            if exit_now:
                exits_out[i] = True
                in_position = False
                current_stop = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits


# max_hold se fija en función de look_bars dentro del propio bucle de salida;
# se define aquí como constante derivada para no añadir un sexto parámetro libre.
max_hold_const = 12