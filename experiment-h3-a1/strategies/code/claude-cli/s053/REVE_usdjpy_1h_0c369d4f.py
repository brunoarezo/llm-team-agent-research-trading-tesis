import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 6, "int"),      # hora UTC de inicio de la ventana de fijacion de Tokio (9:55 JST ~ 00:55 UTC)
    "n_barras": (1, 4, "int"),      # ancho en barras de la ventana de fijacion
    "umbral_d": (0.3, 3.0, "float"),# umbral de desplazamiento normalizado por ATR para disparar el fade
    "hold_bars": (1, 6, "int"),     # barras maximas en la posicion tras la entrada
    "stop_atr": (0.5, 3.0, "float"),# multiplicador de ATR por debajo del minimo de la ventana para el stop
}


def indicators(df, hora_ini, n_barras, umbral_d, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_median200 = atr.rolling(200).median()

    hora_ini_i = int(hora_ini)
    n_barras_i = int(n_barras)
    entry_hour = (hora_ini_i + n_barras_i) % 24
    is_entry_hour = pd.Series(df.index.hour == entry_hour, index=df.index)

    # Todos los desplazamientos usan barras ya cerradas (offsets fijos hacia atras).
    close_prev_ini = close.shift(n_barras_i + 1)   # close de la barra previa a hora_ini
    close_last_window = close.shift(1)             # close de la ultima barra de la ventana
    atr_prev_ini = atr.shift(n_barras_i + 1)
    atr_median_prev_ini = atr_median200.shift(n_barras_i + 1)
    low_window_min = low.rolling(n_barras_i).min().shift(1)

    d = (close_last_window - close_prev_ini) / atr_prev_ini

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median200"] = atr_median200
    out["atr_prev_ini"] = atr_prev_ini
    out["atr_median_prev_ini"] = atr_median_prev_ini
    out["d"] = d
    out["low_window_min"] = low_window_min
    out["is_entry_hour"] = is_entry_hour.astype(int)
    return out


def generate_signals(df, hora_ini, n_barras, umbral_d, hold_bars, stop_atr):
    ind = indicators(df, hora_ini, n_barras, umbral_d, hold_bars, stop_atr)

    is_entry_hour = ind["is_entry_hour"].to_numpy().astype(bool)
    d = ind["d"].to_numpy()
    atr_prev_ini = ind["atr_prev_ini"].to_numpy()
    atr_median_prev_ini = ind["atr_median_prev_ini"].to_numpy()
    low_window_min = ind["low_window_min"].to_numpy()
    low_vals = df["low"].to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = (
        is_entry_hour
        & ~np.isnan(d)
        & ~np.isnan(atr_prev_ini)
        & ~np.isnan(atr_median_prev_ini)
        & (atr_prev_ini > 0)
    )
    signal_raw = valid & (d < -umbral_d) & (atr_prev_ini > atr_median_prev_ini)

    in_position = False
    bars_held = 0
    stop_level = -np.inf
    hold_bars_i = int(hold_bars)

    for i in range(n):
        just_exited = False
        if in_position:
            bars_held += 1
            hit_stop = low_vals[i] < stop_level
            hit_time = bars_held >= hold_bars_i
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                stop_level = -np.inf
                just_exited = True

        if (not in_position) and (not just_exited) and signal_raw[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            stop_level = low_window_min[i] - stop_atr * atr_prev_ini[i]

    return entries, exits