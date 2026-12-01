import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_er": (10, 100, "int"),
    "n_z": (10, 80, "int"),
    "chop_min": (0.2, 0.9, "float"),
    "z_min": (0.5, 3.0, "float"),
    "stop_atr": (1.0, 3.5, "float"),
}

# Tenencia maxima en barras, ligada al horizonte declarado (1.5 jornadas de 6
# barras de 4h). Se escribe como constante para que el optimizador no pueda
# "comprar" Sharpe alargando la posicion.
_HOLD_BARS = 9
_ATR_LEN = 14
_TRADABLE_HOURS = (12, 16, 20)


def indicators(df, n_er, n_z, chop_min, z_min, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- ratio de eficiencia / chop (ventana n_er, desacoplada de n_z) ---
    net_move = (close - close.shift(n_er)).abs()
    path = close.diff().abs().rolling(n_er).sum()
    er = net_move / path.replace(0.0, np.nan)
    chop = 1.0 - er

    # --- z-score de la desviacion bajo la media (ventana n_z) ---
    sma = close.rolling(n_z).mean()
    std = close.rolling(n_z).std()
    z = (close - sma) / std.replace(0.0, np.nan)

    # --- ATR(14), fijo, usado solo para el stop ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_LEN).mean()

    out = pd.DataFrame(
        {
            "er": er,
            "chop": chop,
            "sma": sma,
            "std": std,
            "z": z,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_er, n_z, chop_min, z_min, stop_atr):
    ind = indicators(df, n_er, n_z, chop_min, z_min, stop_atr)
    chop = ind["chop"]
    z = ind["z"]
    atr = ind["atr"]
    close = df["close"]
    open_ = df["open"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if n < 3:
        return entries, exits

    hours = df.index.hour

    start = max(n_er, n_z, _ATR_LEN) + 1
    if start >= n - 1:
        return entries, exits

    position_open = False
    entry_price = None
    frozen_atr = None
    entry_exec_idx = None

    t = start
    while t < n - 1:
        chop_t = chop.iloc[t]
        z_t = z.iloc[t]
        atr_t = atr.iloc[t]

        if position_open:
            bars_held = t - entry_exec_idx
            close_t = close.iloc[t]

            cond_mean_revert = (not np.isnan(z_t)) and (z_t >= 0.0)
            cond_stop = (frozen_atr is not None) and (not np.isnan(frozen_atr)) and (
                close_t < (entry_price - stop_atr * frozen_atr)
            )
            cond_hold = bars_held >= _HOLD_BARS

            if cond_mean_revert or cond_stop or cond_hold:
                exec_idx = t + 1
                # Si la barra de ejecucion cae en 00:00, se pasa a la
                # siguiente barra operable (04:00).
                if hours[exec_idx] == 0 and exec_idx < n - 1:
                    exec_idx += 1
                exec_idx = min(exec_idx, n - 1)

                exits.iloc[exec_idx] = True
                position_open = False
                entry_price = None
                frozen_atr = None
                entry_exec_idx = None

                t = exec_idx
                continue
        else:
            valid = (
                not np.isnan(chop_t)
                and not np.isnan(z_t)
                and not np.isnan(atr_t)
                and chop_t >= chop_min
                and z_t <= -z_min
            )
            if valid:
                nxt = t + 1
                if hours[nxt] in _TRADABLE_HOURS:
                    entries.iloc[nxt] = True
                    position_open = True
                    entry_price = open_.iloc[nxt]
                    frozen_atr = atr_t
                    entry_exec_idx = nxt
                    t = nxt
                    continue
                # Si la barra siguiente es asiatica (00:00/04:00/08:00), la
                # senal se descarta sin postergarse.

        t += 1

    return entries, exits