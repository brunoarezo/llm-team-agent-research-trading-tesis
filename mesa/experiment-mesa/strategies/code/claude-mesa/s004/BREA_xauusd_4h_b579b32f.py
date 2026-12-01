import pandas as pd
import numpy as np

PARAM_SPACE = {
    "level_n": (10, 60, "int"),
    "quiet_mult": (0.3, 1.1, "float"),
    "exp_mult": (1.1, 3.2, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, level_n, quiet_mult, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    med_range = rng.rolling(50, min_periods=50).median()

    # Nivel: maximo de los cierres de las level_n barras PREVIAS (sin la actual)
    level = close.shift(1).rolling(level_n, min_periods=level_n).max()

    # Barra en la que el cierre de ESA barra supero su propio nivel (quiebre ya materializado)
    breakout = close > level
    breakout_level = level.where(breakout)

    # Nivel "reconquistado": el mas alto de los quiebres ocurridos en las 8 barras anteriores
    # (shift(1) para no mirar la barra actual, rolling(8) sobre barras ya cerradas)
    recon_level = breakout_level.shift(1).rolling(8, min_periods=1).max()

    mid = (high + low) / 2.0

    quiet_thresh = quiet_mult * med_range
    exp_thresh = exp_mult * med_range

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["med_range"] = med_range
    out["level"] = level
    out["recon_level"] = recon_level
    out["mid"] = mid
    out["quiet_thresh"] = quiet_thresh
    out["exp_thresh"] = exp_thresh
    return out


def generate_signals(df, level_n, quiet_mult, exp_mult, hold_max):
    ind = indicators(df, level_n, quiet_mult, exp_mult, hold_max)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    rng = ind["range"].to_numpy()
    recon_level = ind["recon_level"].to_numpy()
    mid = ind["mid"].to_numpy()
    quiet_thresh = ind["quiet_thresh"].to_numpy()
    exp_thresh = ind["exp_thresh"].to_numpy()

    hours = df.index.hour.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    bars_held = 0
    pending_exit = False  # salida debida en una barra de 00:00, se posterga a la siguiente

    for i in range(n):
        if in_position:
            if pending_exit:
                # ejecuta en el cierre de la barra inmediatamente siguiente a la de 00:00
                exits[i] = True
                in_position = False
                pending_exit = False
                continue

            bars_held += 1
            should_exit = False

            if close[i] < stop_price:
                should_exit = True
            elif (not np.isnan(exp_thresh[i])) and rng[i] >= exp_thresh[i] and close[i] > entry_price:
                should_exit = True
            elif bars_held >= hold_max:
                should_exit = True

            if should_exit:
                if hours[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False

        if (not in_position) and (not pending_exit):
            if hours[i] != 0 and not np.isnan(recon_level[i]):
                cond_sobre_nivel = close[i] >= recon_level[i]
                cond_quieta = (not np.isnan(quiet_thresh[i])) and rng[i] <= quiet_thresh[i]
                cond_fuerza = close[i] >= mid[i]

                if cond_sobre_nivel and cond_quieta and cond_fuerza:
                    entries[i] = True
                    in_position = True
                    entry_price = close[i]
                    stop_price = low[i]
                    bars_held = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)