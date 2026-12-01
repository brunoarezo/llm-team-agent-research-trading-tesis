import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.0, 3.5, "float"),
    "n_atr": (5, 50, "int"),
    "tercio": (0.5, 0.9, "float"),
    "n_vol": (5, 40, "int"),
    "hold_bars": (3, 60, "int"),
}


def _atr(df, n_atr):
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
    return atr


def indicators(df, k_rango, n_atr, tercio, n_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    atr = _atr(df, n_atr)
    atr_prev = atr.shift(1)

    rango_ratio = rango / atr_prev

    denom = (high - low).replace(0.0, np.nan)
    posicion_cierre = (close - low) / denom

    bajista = (close < close.shift(1)).astype(float)

    ret = close.pct_change()
    vol_realizada = ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_mediana = vol_realizada.rolling(window=250, min_periods=250).median()

    out = pd.DataFrame(
        {
            "rango": rango,
            "atr_prev": atr_prev,
            "rango_ratio": rango_ratio,
            "posicion_cierre": posicion_cierre,
            "bajista": bajista,
            "vol_realizada": vol_realizada,
            "vol_mediana": vol_mediana,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_rango, n_atr, tercio, n_vol, hold_bars):
    ind = indicators(df, k_rango, n_atr, tercio, n_vol, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    cond_rango = ind["rango_ratio"] > k_rango
    cond_bajista = ind["bajista"] > 0.5
    cond_tercio = ind["posicion_cierre"] > tercio
    cond_vol = ind["vol_realizada"] > ind["vol_mediana"]

    condicion = cond_rango & cond_bajista & cond_tercio & cond_vol
    condicion = condicion.fillna(False)

    entries = condicion.shift(1).fillna(False).astype(bool)

    exits = pd.Series(False, index=df.index)

    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    close_vals = close.to_numpy()
    cond_vals = condicion.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    objetivo_high = np.nan
    objetivo_low = np.nan
    barras_en_pos = 0

    for i in range(n):
        if in_position:
            barras_en_pos += 1
            salir = False
            if close_vals[i] > objetivo_high:
                salir = True
            elif close_vals[i] < objetivo_low:
                salir = True
            elif barras_en_pos >= hold_bars:
                salir = True

            if salir:
                exits_vals[i] = True
                in_position = False
                objetivo_high = np.nan
                objetivo_low = np.nan
                barras_en_pos = 0

        if not in_position and i > 0 and cond_vals[i - 1]:
            in_position = True
            objetivo_high = high_vals[i - 1]
            objetivo_low = low_vals[i - 1]
            barras_en_pos = 0

    exits = pd.Series(exits_vals, index=df.index).astype(bool)

    return entries, exits