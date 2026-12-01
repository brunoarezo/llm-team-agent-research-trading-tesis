import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ruptura": (10, 60, "int"),
    "m_media": (20, 100, "int"),
    "k_pendiente": (5, 30, "int"),
    "a_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_ruptura, m_media, k_pendiente, a_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de las últimas n_ruptura barras, excluyendo la actual
    max_n = high.shift(1).rolling(window=n_ruptura, min_periods=n_ruptura).max()

    # Media móvil simple de m_media barras
    sma_m = close.rolling(window=m_media, min_periods=m_media).mean()

    # Pendiente: valor actual de la media vs su valor k_pendiente barras atrás
    sma_m_prev = sma_m.shift(k_pendiente)
    pendiente = sma_m - sma_m_prev

    # ATR de m_media barras (True Range con barras cerradas previas)
    prev_close = close.shift(1)
    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_m = tr.rolling(window=m_media, min_periods=m_media).mean()

    out = pd.DataFrame(index=df.index)
    out["max_n"] = max_n
    out["sma_m"] = sma_m
    out["pendiente"] = pendiente
    out["atr_m"] = atr_m
    return out


def generate_signals(df, n_ruptura, m_media, k_pendiente, a_atr):
    close = df["close"]
    ind = indicators(df, n_ruptura, m_media, k_pendiente, a_atr)

    max_n = ind["max_n"]
    sma_m = ind["sma_m"]
    pendiente = ind["pendiente"]
    atr_m = ind["atr_m"]

    cond_ruptura = close > max_n
    cond_pendiente = pendiente > 0.0

    valid = max_n.notna() & sma_m.notna() & pendiente.notna() & atr_m.notna()

    entries = (cond_ruptura & cond_pendiente & valid).fillna(False)
    entries = entries.copy()
    entries.name = None

    n = len(df)
    close_vals = close.to_numpy(copy=True)
    sma_vals = sma_m.to_numpy(copy=True)
    atr_vals = atr_m.to_numpy(copy=True)
    entries_vals = entries.to_numpy(copy=True)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    max_since_entry = np.nan

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                max_since_entry = close_vals[i]
        else:
            if close_vals[i] > max_since_entry:
                max_since_entry = close_vals[i]

            atr_val = atr_vals[i]
            sma_val = sma_vals[i]
            price = close_vals[i]

            stop_vol_hit = (
                not np.isnan(atr_val)
                and price < (max_since_entry - a_atr * atr_val)
            )
            stop_sma_hit = (not np.isnan(sma_val)) and (price < sma_val)

            if stop_vol_hit or stop_sma_hit:
                exits_arr[i] = True
                in_position = False
                max_since_entry = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits