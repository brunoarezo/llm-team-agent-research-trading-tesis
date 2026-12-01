import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rank_n": (30, 150, "int"),
    "comp_pct": (10.0, 50.0, "float"),
    "don_n": (5, 40, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, atr_n, rank_n, comp_pct, don_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    def _pct_rank(x):
        # percentil del ultimo valor de la ventana respecto al resto (0-100),
        # usando solo datos dentro de la propia ventana (pasado/actual, sin fuga)
        if len(x) < 2:
            return np.nan
        last = x[-1]
        return float((x < last).sum()) / (len(x) - 1) * 100.0

    atr_percentile = atr.rolling(rank_n, min_periods=rank_n).apply(_pct_rank, raw=True)

    # canal de Donchian excluyendo la barra actual (shift previo al rolling)
    donchian_high = high.shift(1).rolling(don_n, min_periods=don_n).max()
    donchian_low = low.shift(1).rolling(don_n, min_periods=don_n).min()

    # mediana de volumen de las últimas rank_n barras, excluyendo la actual
    vol_median = volume.shift(1).rolling(rank_n, min_periods=rank_n).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["vol_median"] = vol_median
    return out


def generate_signals(df, atr_n, rank_n, comp_pct, don_n, hold_max):
    ind = indicators(df, atr_n, rank_n, comp_pct, don_n, hold_max)
    close = df["close"]
    volume = df["volume"]

    # contracción activa en la barra PREVIA (shift adicional de 1)
    contraction_active = (ind["atr_percentile"] < comp_pct).shift(1)
    contraction_active = contraction_active.fillna(False).astype(bool)

    breakout_long = (close > ind["donchian_high"]).fillna(False).astype(bool)
    volume_confirm = (volume > ind["vol_median"]).fillna(False).astype(bool)

    entries_raw = (contraction_active & breakout_long & volume_confirm).to_numpy(copy=True)
    channel_exit_raw = (close < ind["donchian_low"]).fillna(False).astype(bool).to_numpy(copy=True)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if channel_exit_raw[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_raw[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits