import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mom_thr": (0.1, 1.5, "float"),
    "trail_atr": (3, 20, "int"),
}

# Constantes del mecanismo (no son parámetros libres)
_L = 720          # ventana de momento (~7.5 jornadas en 15min)
_VOL_WIN = 2880    # ventana de dispersión
_ATR_WIN = 96      # ~1 jornada
_REFRACTORY = 240  # barras de espera entre entradas


def indicators(df, mom_thr, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Momento normalizado por volatilidad (z)
    log_ret = np.log(close / close.shift(1))
    sigma_bar = log_ret.rolling(_VOL_WIN).std()
    mom = close / close.shift(_L) - 1.0
    z = mom / (sigma_bar * np.sqrt(_L))

    # ATR de 96 barras (constante del mecanismo, no parámetro)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr96 = tr.rolling(_ATR_WIN).mean()

    out = pd.DataFrame(
        {
            "z": z,
            "atr96": atr96,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, mom_thr, trail_atr):
    ind = indicators(df, mom_thr, trail_atr)
    z = ind["z"]
    atr96 = ind["atr96"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    z_prev = z.shift(1)
    # EVENTO = cruce al alza del umbral (no estado "z alto"), usando solo
    # información de la barra actual y la anterior, ambas cerradas.
    cross_up = (z > mom_thr) & (z_prev <= mom_thr) & z.notna() & z_prev.notna()

    z_vals = z.values
    cross_vals = cross_up.values
    close_vals = close.values
    atr_vals = atr96.values

    in_position = False
    last_entry_idx = -(_REFRACTORY + 1)
    max_close = None

    entries_arr = entries.values
    exits_arr = exits.values

    for i in range(n):
        if in_position:
            if close_vals[i] > max_close:
                max_close = close_vals[i]
            atr_i = atr_vals[i]
            if not np.isnan(atr_i) and close_vals[i] <= (max_close - trail_atr * atr_i):
                exits_arr[i] = True
                in_position = False
                max_close = None
                continue

        if (not in_position) and cross_vals[i]:
            if (i - last_entry_idx) > _REFRACTORY:
                entries_arr[i] = True
                in_position = True
                last_entry_idx = i
                max_close = close_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits