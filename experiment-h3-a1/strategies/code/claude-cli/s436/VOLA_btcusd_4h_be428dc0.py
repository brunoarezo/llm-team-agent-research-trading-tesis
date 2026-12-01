import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 30, "int"),
    "vol_pct": (70, 90, "int"),
    "decay_bars": (3, 12, "int"),
    "max_hold": (6, 42, "int"),
}


def indicators(df, vol_window, vol_pct, decay_bars, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range y volatilidad realizada (media móvil del true range)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    realized_vol = tr.rolling(vol_window).mean()

    # Percentil histórico de la volatilidad realizada sobre una ventana de 500 barras,
    # calculado de forma expansiva/rodante usando solo datos pasados (incluye la barra actual).
    hist_window = 500
    vol_percentile = realized_vol.rolling(hist_window, min_periods=vol_window).rank(pct=True) * 100.0

    # Umbral de percentil alcanzado en alguna de las últimas decay_bars barras (incluyendo la actual)
    was_high_vol = (vol_percentile > vol_pct).rolling(decay_bars).max().astype(bool)

    # Volatilidad actual vs la de hace decay_bars barras (decaimiento)
    vol_decaying = realized_vol < realized_vol.shift(decay_bars)

    # Estabilización: true range de la barra recién cerrada por debajo de su media de vol_window barras
    tr_mean = tr.rolling(vol_window).mean()
    range_stable = tr < tr_mean

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["was_high_vol"] = was_high_vol.astype(float)
    out["vol_decaying"] = vol_decaying.astype(float)
    out["range_stable"] = range_stable.astype(float)

    return out


def generate_signals(df, vol_window, vol_pct, decay_bars, max_hold):
    ind = indicators(df, vol_window, vol_pct, decay_bars, max_hold)

    was_high_vol = ind["was_high_vol"].astype(bool)
    vol_decaying = ind["vol_decaying"].astype(bool)
    range_stable = ind["range_stable"].astype(bool)
    vol_percentile = ind["vol_percentile"]

    valid = vol_percentile.notna() & ind["realized_vol"].notna() & ind["tr"].notna()

    entries = (was_high_vol & vol_decaying & range_stable & valid).fillna(False)

    exit_vol_signal = (vol_percentile < (vol_pct - 20)).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_vol_signal.iloc[i] or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries.iloc[i]:
                in_position = True
                bars_held = 0

    # Evitar que una barra sea simultáneamente entrada y salida tras cerrar posición
    exits = exits & (~entries)

    return entries, exits