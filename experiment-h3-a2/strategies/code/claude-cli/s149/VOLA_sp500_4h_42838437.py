import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),          # ventana para ATR y media de volumen
    "k_atr": (0.5, 3.0, "float"), # múltiplo de ATR para definir caída anómala
    "vol_mult": (1.0, 3.0, "float"),  # múltiplo de volumen medio para exigir tics anómalos
    "exit_ma": (3, 20, "int"),    # media corta de recuperación para salir
    "hold_max": (3, 30, "int"),   # barras máximas en posición
}


def indicators(df, n, k_atr, vol_mult, exit_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True Range / ATR clásico, solo con datos hasta la barra actual
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()

    vol_med = volume.rolling(n, min_periods=n).mean()

    ret = close / close.shift(1) - 1

    close_ma_exit = close.rolling(exit_ma, min_periods=exit_ma).mean()

    # umbral de caída anómala expresado como retorno (negativo)
    drop_threshold = -k_atr * (atr / close)

    out = pd.DataFrame(
        {
            "ret": ret,
            "atr": atr,
            "vol_med": vol_med,
            "close_ma_exit": close_ma_exit,
            "drop_threshold": drop_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k_atr, vol_mult, exit_ma, hold_max):
    ind = indicators(df, n, k_atr, vol_mult, exit_ma, hold_max)

    close = df["close"]
    volume = df["volume"]

    bearish = close < close.shift(1)
    entries_raw = (
        (ind["ret"] < ind["drop_threshold"])
        & (volume > vol_mult * ind["vol_med"])
        & bearish
    )
    entries = entries_raw.fillna(False).astype(bool)

    close_vals = close.to_numpy()
    ma_exit_vals = ind["close_ma_exit"].to_numpy()
    entries_arr = entries.to_numpy()

    n_bars = len(df)
    exits_arr = np.zeros(n_bars, dtype=bool)

    position = False
    hold_count = 0

    for i in range(n_bars):
        if position:
            hold_count += 1
            ma_val = ma_exit_vals[i]
            recovered = (not np.isnan(ma_val)) and (close_vals[i] > ma_val)
            timed_out = hold_count >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                position = False
                hold_count = 0

        if entries_arr[i] and not position:
            position = True
            hold_count = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits