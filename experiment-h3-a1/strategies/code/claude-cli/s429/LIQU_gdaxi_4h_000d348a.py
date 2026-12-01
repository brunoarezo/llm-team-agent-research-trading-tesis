import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_pctile": (1, 15, "float"),
    "act_pctile": (40, 90, "float"),
    "mean_window": (5, 50, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, ret_pctile, act_pctile, mean_window, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # Percentil del retorno actual dentro de la ventana de las ultimas 500 barras
    # (ventana movil, solo informacion pasada, incluye la barra actual)
    ret_rank_pct = ret.rolling(500, min_periods=50).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    ) * 100.0

    # Percentil del volumen actual dentro de las ultimas 100 barras
    vol_rank_pct = volume.rolling(100, min_periods=20).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    ) * 100.0

    # Posicion del cierre dentro del rango de la barra (0 = minimo, 1 = maximo)
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range
    close_pos = close_pos.fillna(0.5)

    sma = close.rolling(mean_window, min_periods=1).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_rank_pct"] = ret_rank_pct
    out["vol_rank_pct"] = vol_rank_pct
    out["close_pos"] = close_pos
    out["sma"] = sma
    return out


def generate_signals(df, ret_pctile, act_pctile, mean_window, hold_bars):
    ind = indicators(df, ret_pctile, act_pctile, mean_window, hold_bars)

    cap_bar = (
        (ind["ret_rank_pct"] <= ret_pctile)
        & (ind["vol_rank_pct"] >= act_pctile)
        & (ind["close_pos"] <= (1.0 / 3.0))
    ).fillna(False)

    # Entrada en la apertura de la barra siguiente a la barra de capitulacion
    entries = cap_bar.shift(1).fillna(False).astype(bool)

    close = df["close"]
    sma = ind["sma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            recovered = bool(close.iloc[i] >= sma.iloc[i]) if not pd.isna(sma.iloc[i]) else False
            if recovered or bars_in_pos >= hold_bars:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
        if entries.iloc[i] and not in_pos:
            in_pos = True
            bars_in_pos = 0

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits