import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "look_n": (10, 60, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "recup_frac": (0.2, 0.8, "float"),
}


def _session_bar_index(df):
    dates = df.index.normalize()
    change = dates != pd.Series(dates).shift(1).values
    idx = np.zeros(len(df), dtype=int)
    counter = -1
    prev_date = None
    for i, d in enumerate(dates):
        if prev_date is None or d != prev_date:
            counter = 0
        else:
            counter += 1
        idx[i] = counter
        prev_date = d
    return pd.Series(idx, index=df.index)


def indicators(df, atr_n, look_n, k_atr, recup_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    # máximo de las últimas look_n barras CERRADAS (excluye la barra actual)
    rolling_high = high.shift(1).rolling(window=look_n, min_periods=look_n).max()

    drawdown = rolling_high - close
    threshold = k_atr * atr

    session_bar_idx = _session_bar_index(df)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["drawdown"] = drawdown
    out["threshold"] = threshold
    out["session_bar_idx"] = session_bar_idx
    out["recovery_target"] = close  # placeholder informativo (definido dinámicamente en la salida)
    return out


def generate_signals(df, atr_n, look_n, k_atr, recup_frac):
    ind = indicators(df, atr_n, look_n, k_atr, recup_frac)

    close = df["close"]
    rolling_high = ind["rolling_high"]
    drawdown = ind["drawdown"]
    threshold = ind["threshold"]
    session_bar_idx = ind["session_bar_idx"]

    valid = rolling_high.notna() & threshold.notna()
    not_first_bar_of_session = session_bar_idx > 0

    entries = valid & not_first_bar_of_session & (drawdown > threshold)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    dates = df.index.normalize()

    entry_price = np.nan
    entry_ref_high = np.nan
    entry_target = np.nan
    in_position = False
    entry_date = None

    entries_arr = entries.values
    close_arr = close.values
    rolling_high_arr = rolling_high.values
    dates_arr = dates.values

    for i in range(n):
        if in_position:
            # salida por cambio de sesión (cierre de sesión regular del día de entrada)
            if dates_arr[i] != entry_date:
                exits.iloc[i - 1] = True if i - 1 >= 0 else exits.iloc[i - 1]
                in_position = False
                entry_date = None
            else:
                if close_arr[i] >= entry_target:
                    exits.iloc[i] = True
                    in_position = False
                    entry_date = None

        if not in_position and entries_arr[i]:
            entry_price = close_arr[i]
            entry_ref_high = rolling_high_arr[i]
            entry_target = entry_price + recup_frac * (entry_ref_high - entry_price)
            in_position = True
            entry_date = dates_arr[i]

    # si queda posición abierta al final de los datos, cerrarla en la última barra
    if in_position and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits