import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "n_seq": (3, 15, "int"),
    "pos_baja": (0.05, 0.45, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
}

_ATR_MEDIAN_WINDOW = 200


def indicators(df, n_rango, n_seq, pos_baja, mult_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango de las ultimas n_rango barras cerradas (incluida la actual, que
    # en el momento de evaluar la senal ya esta cerrada)
    roll_high = high.rolling(n_rango, min_periods=n_rango).max()
    roll_low = low.rolling(n_rango, min_periods=n_rango).min()
    rango = roll_high - roll_low

    # Posicion del cierre dentro del rango: 0 = extremo inferior, 1 = extremo superior
    close_pos = (close - roll_low) / rango.replace(0.0, np.nan)

    # Mediana de precios del rango (nivel de reversion para la salida)
    median_close = close.rolling(n_rango, min_periods=n_rango).median()

    # Retorno acumulado de las ultimas n_seq barras
    ret_seq = close / close.shift(n_seq) - 1.0

    # Rango verdadero medio (proxy de volatilidad) y su mediana de largo plazo
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_rango, min_periods=n_rango).mean()
    atr_median = atr.rolling(_ATR_MEDIAN_WINDOW, min_periods=_ATR_MEDIAN_WINDOW).median()
    vol_ratio = atr / atr_median.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "roll_high": roll_high,
            "roll_low": roll_low,
            "rango": rango,
            "close_pos": close_pos,
            "median_close": median_close,
            "ret_seq": ret_seq,
            "atr": atr,
            "atr_median": atr_median,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, n_seq, pos_baja, mult_vol, hold_bars):
    ind = indicators(df, n_rango, n_seq, pos_baja, mult_vol, hold_bars)

    cond_extremo_bajo = ind["close_pos"] < pos_baja
    cond_debilidad = ind["ret_seq"] < 0.0
    cond_no_crisis = ind["vol_ratio"] <= mult_vol

    raw_entry = (cond_extremo_bajo & cond_debilidad & cond_no_crisis).fillna(False)

    close_vals = df["close"].to_numpy()
    median_vals = ind["median_close"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            m = median_vals[i]
            recuperado = (not np.isnan(m)) and (close_vals[i] >= m)
            tiempo_agotado = bars_in_position >= hold_bars
            if recuperado or tiempo_agotado:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits