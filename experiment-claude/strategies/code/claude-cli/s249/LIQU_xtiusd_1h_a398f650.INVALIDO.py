import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (10, 60, "int"),
    "a_min": (1.2, 4.0, "float"),
    "r_max": (0.5, 1.5, "float"),
    "pos_max": (0.15, 0.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, w, a_min, r_max, pos_max, hold_max):
    # Actividad de tics relativa: volumen de la barra / media móvil de volumen
    vol_mean = df["volume"].rolling(window=w, min_periods=w).mean()
    act = df["volume"] / vol_mean.replace(0, np.nan)

    # Rango de precio relativo: rango de la barra / media móvil del rango
    rng_abs = df["high"] - df["low"]
    rng_mean = rng_abs.rolling(window=w, min_periods=w).mean()
    rng = rng_abs / rng_mean.replace(0, np.nan)

    # Posición del cierre dentro de su propio rango (0 = mínimo, 1 = máximo)
    close_pos = (df["close"] - df["low"]) / rng_abs.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["rng"] = rng
    out["close_pos"] = close_pos
    out["vol_mean"] = vol_mean
    out["rng_mean"] = rng_mean
    return out


def generate_signals(df, w, a_min, r_max, pos_max, hold_max):
    ind = indicators(df, w, a_min, r_max, pos_max, hold_max)

    act = ind["act"]
    rng = ind["rng"]
    close_pos = ind["close_pos"]

    # Divergencia tics/rango: mucha actividad, rango ordinario, cierre débil
    # (absorción de ventas -> posible reversión al alza).
    cond_entry = (act > a_min) & (rng < r_max) & (close_pos < pos_max)
    cond_entry = cond_entry.fillna(False).to_numpy()

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    n = len(df)
    hold_max_int = int(round(hold_max))

    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_position = False
    bars_in_trade = 0
    signal_high = np.nan

    for i in range(n):
        exit_now = False
        if in_position:
            bars_in_trade += 1
            # Salida por objetivo: el cierre supera el máximo de la barra de señal
            # (absorción completada), o por tiempo máximo de sostenimiento.
            if close[i] > signal_high or bars_in_trade >= hold_max_int:
                exit_now = True

        if exit_now:
            exits.iloc[i] = True
            in_position = False
            bars_in_trade = 0
            signal_high = np.nan

        if (not in_position) and (not exit_now) and cond_entry[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            signal_high = high[i]

    return entries, exits