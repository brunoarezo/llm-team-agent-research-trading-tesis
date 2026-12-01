import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_win": (15, 70, "int"),
    "comp_win": (3, 15, "int"),
    "comp_pct": (0.2, 0.6, "float"),
    "trail_win": (4, 25, "int"),
    "hold_max": (10, 50, "int"),
}


def indicators(df, donchian_win, comp_win, comp_pct, trail_win, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # Rango máximo de las últimas donchian_win barras CERRADAS (excluye actual)
    donchian_high = close.shift(1).rolling(donchian_win).max()

    # True range y su media móvil (volatilidad reciente, de barras ya cerradas
    # salvo la actual, que se usa solo para evaluar la barra de quiebre)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_comp = tr.rolling(comp_win).mean()

    # Percentil de ese ATR corto dentro de su propia historia de donchian_win
    # barras (rolling, sin usar info futura): rank de la última observación
    def _rolling_pctrank(s, win):
        def pct_of_last(x):
            if np.isnan(x[-1]):
                return np.nan
            return (x <= x[-1]).sum() / len(x)

        return s.rolling(win).apply(pct_of_last, raw=True)

    atr_pctrank = _rolling_pctrank(atr_comp, donchian_win)

    # Posición del cierre dentro del rango de la barra
    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    breakout_close = close > donchian_high
    compression_ok = atr_pctrank < comp_pct
    strong_close = close_pos > 0.6

    breakout_confirmed = breakout_close & compression_ok & strong_close

    trail_low = low.shift(1).rolling(trail_win).min()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "atr_comp": atr_comp,
            "atr_pctrank": atr_pctrank,
            "close_pos": close_pos,
            "breakout_confirmed": breakout_confirmed.astype(float),
            "trail_low": trail_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_win, comp_win, comp_pct, trail_win, hold_max):
    ind = indicators(df, donchian_win, comp_win, comp_pct, trail_win, hold_max)
    close = df["close"]

    # Entrada en la barra SIGUIENTE a la barra de quiebre confirmado
    entries = ind["breakout_confirmed"].shift(1).fillna(False).astype(bool)

    trail_low = ind["trail_low"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    trail_arr = trail_low.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            trail_val = trail_arr[i]
            hit_trail = (not np.isnan(trail_val)) and (close_arr[i] < trail_val)
            hit_time = bars_in_pos >= hold_max
            if hit_trail or hit_time:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits