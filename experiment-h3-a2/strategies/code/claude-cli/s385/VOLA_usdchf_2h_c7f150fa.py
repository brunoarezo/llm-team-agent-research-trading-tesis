import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 30, "int"),
    "n_filtro": (10, 50, "int"),
    "k_rango": (1.5, 4.0, "float"),
    "tercio": (0.2, 0.45, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_atr, n_filtro, k_rango, tercio, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    rango = high - low
    rango_rel = rango / atr

    pos_en_rango = (close - low) / rango.replace(0, np.nan)

    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()
    sma_atr_periodo = close.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango"] = rango
    out["rango_rel"] = rango_rel
    out["pos_en_rango"] = pos_en_rango
    out["sma_filtro"] = sma_filtro
    out["sma_atr_periodo"] = sma_atr_periodo
    return out


def generate_signals(df, n_atr, n_filtro, k_rango, tercio, hold_max):
    ind = indicators(df, n_atr, n_filtro, k_rango, tercio, hold_max)
    close = df["close"]

    rango_rel_prev = ind["rango_rel"].shift(1)
    pos_en_rango_prev = ind["pos_en_rango"].shift(1)
    sma_filtro_prev = ind["sma_filtro"].shift(1)

    cond_expansion = rango_rel_prev > k_rango
    cond_tercio_inf = pos_en_rango_prev < tercio
    cond_estructura = close.shift(1) > sma_filtro_prev

    entries_raw = cond_expansion & cond_tercio_inf & cond_estructura
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sma_atr_periodo = ind["sma_atr_periodo"]

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_atr_periodo.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            reversion_completa = (
                not np.isnan(sma_arr[i]) and close_arr[i] > sma_arr[i]
            )
            tiempo_agotado = bars_in_trade >= hold_max
            if reversion_completa or tiempo_agotado:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits