import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m_trend": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "k_dev": (0.5, 3.0, "float"),
    "pos_rango": (0.5, 0.9, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, m_trend, n_atr, k_dev, pos_rango, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    m = int(m_trend)
    half_m = max(1, m // 2)

    ma_m = close.rolling(window=m, min_periods=m).mean()
    ma_m_half_ago = ma_m.shift(half_m)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_n = tr.rolling(window=int(n_atr), min_periods=int(n_atr)).mean()

    desviacion = (ma_m - close) / atr_n.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    close_pos_en_rango = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "ma_m": ma_m,
            "ma_m_half_ago": ma_m_half_ago,
            "atr_n": atr_n,
            "desviacion": desviacion,
            "close_pos_en_rango": close_pos_en_rango,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m_trend, n_atr, k_dev, pos_rango, hold_max):
    ind = indicators(df, m_trend, n_atr, k_dev, pos_rango, hold_max)
    close = df["close"]

    tendencia_intacta = ind["ma_m"] > ind["ma_m_half_ago"]
    retroceso_normalizado = ind["desviacion"] > k_dev
    recuperacion_cierre = ind["close_pos_en_rango"] > pos_rango

    valid = (
        ind["ma_m"].notna()
        & ind["ma_m_half_ago"].notna()
        & ind["atr_n"].notna()
        & ind["close_pos_en_rango"].notna()
    )

    entries = tendencia_intacta & retroceso_normalizado & recuperacion_cierre & valid
    entries = entries.fillna(False)

    cierre_sobre_media = (close > ind["ma_m"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    hold = int(hold_max)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    cierre_sobre_media_arr = cierre_sobre_media.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if cierre_sobre_media_arr[i] or bars_in_trade >= hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits