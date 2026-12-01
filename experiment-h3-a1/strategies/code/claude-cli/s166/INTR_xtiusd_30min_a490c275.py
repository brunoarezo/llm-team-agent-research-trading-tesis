import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "eu_close_h": (0, 23, "int"),      # hora (0-23) en la que cierra el bloque europeo que se mide
    "block_bars": (4, 24, "int"),      # nº de barras de 30min que componen el bloque europeo (2h a 12h)
    "disp_thr": (0.1, 3.0, "float"),   # umbral de desplazamiento normalizado por ATR50
    "tick_mult": (0.5, 3.0, "float"),  # múltiplo del volumen medio (20 días) a la misma hora
    "hold_bars": (2, 20, "int"),       # barras que se mantiene la posición tras la entrada
}


def indicators(df, eu_close_h, block_bars, disp_thr, tick_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    close_ago = close.shift(block_bars)
    block_return = close / close_ago - 1.0
    disp_norm = (close - close_ago) / atr50

    block_vol = volume.rolling(block_bars, min_periods=block_bars).sum()
    block_low = low.rolling(block_bars, min_periods=block_bars).min()

    is_close_bar = pd.Series(
        (df.index.hour == eu_close_h) & (df.index.minute == 0),
        index=df.index,
    )

    # media de volumen del bloque en las ultimas 20 ocurrencias de esa misma hora,
    # excluyendo el propio dia (shift(1) sobre la serie reducida a solo esas horas)
    block_vol_at_close = block_vol[is_close_bar]
    vol_avg20_reduced = block_vol_at_close.rolling(20, min_periods=5).mean().shift(1)
    block_vol_avg20 = pd.Series(np.nan, index=df.index)
    block_vol_avg20.loc[vol_avg20_reduced.index] = vol_avg20_reduced.values

    vol_ratio = block_vol / block_vol_avg20

    out = pd.DataFrame(
        {
            "atr50": atr50,
            "block_return": block_return,
            "disp_norm": disp_norm,
            "block_vol": block_vol,
            "block_vol_avg20": block_vol_avg20,
            "vol_ratio": vol_ratio,
            "block_low": block_low,
            "is_close_bar": is_close_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, eu_close_h, block_bars, disp_thr, tick_mult, hold_bars):
    ind = indicators(df, eu_close_h, block_bars, disp_thr, tick_mult, hold_bars)

    n = len(df)
    close_arr = df["close"].to_numpy()
    is_close_bar = ind["is_close_bar"].to_numpy().astype(bool)
    disp_norm = ind["disp_norm"].to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()
    block_low = ind["block_low"].to_numpy()

    valid = is_close_bar & ~np.isnan(disp_norm) & ~np.isnan(vol_ratio)
    signal_at_close = np.zeros(n, dtype=bool)
    signal_at_close[valid] = (disp_norm[valid] > disp_thr) & (vol_ratio[valid] > tick_mult)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            if (close_arr[i] < stop_level) or (bars_held >= hold_bars):
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                stop_level = -np.inf
                continue

        if (not in_position) and i > 0 and signal_at_close[i - 1]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0
            stop_level = block_low[i - 1] if not math.isnan(block_low[i - 1]) else -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits