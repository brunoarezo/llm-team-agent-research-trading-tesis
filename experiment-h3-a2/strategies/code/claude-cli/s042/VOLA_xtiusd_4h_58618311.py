import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 4.0, "float"),
    "vol_mult": (1.0, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, k, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range y ATR (SMA), sin usar información futura.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Retorno de cierre a cierre.
    ret = close.pct_change()

    # Posicion del cierre dentro del rango de la barra (0 = minimo, 1 = maximo).
    bar_range = (high - low).replace(0, np.nan)
    range_pos = (close - low) / bar_range

    # Mediana movil de volumen (50 barras pasadas, incluye la barra actual).
    vol_median50 = volume.rolling(50).median()

    # Umbral de retorno negativo escalado por ATR relativo al precio.
    ret_threshold = -k * atr / close

    # Barra de choque: caida fuerte + cierre en tercio inferior + volumen anomalo.
    shock = (
        (ret < ret_threshold)
        & (range_pos < (1.0 / 3.0))
        & (volume > vol_mult * vol_median50)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret"] = ret
    out["range_pos"] = range_pos
    out["vol_median50"] = vol_median50
    out["ret_threshold"] = ret_threshold
    out["shock"] = shock.astype(float)
    return out


def generate_signals(df, atr_n, k, vol_mult, hold_bars):
    ind = indicators(df, atr_n, k, vol_mult, hold_bars)
    shock = ind["shock"].astype(bool).to_numpy()

    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    shock_high = np.nan
    shock_low = np.nan
    bars_in_trade = 0

    for i in range(1, n):
        if not in_position:
            # La barra i-1 ya cerro como barra de choque; confirmamos en la
            # apertura/cierre de la barra siguiente (i) que no hubo continuacion:
            # el precio se mantiene por encima del minimo de la barra de choque.
            if shock[i - 1] and close_arr[i] > low_arr[i - 1]:
                entries[i] = True
                in_position = True
                shock_high = high_arr[i - 1]
                shock_low = low_arr[i - 1]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            hit_target = close_arr[i] > shock_high
            hit_invalidation = close_arr[i] < shock_low
            hit_timeout = bars_in_trade >= hold_bars
            if hit_target or hit_invalidation or hit_timeout:
                exits[i] = True
                in_position = False
                shock_high = np.nan
                shock_low = np.nan
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s