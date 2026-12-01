import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "close_pos": (0.5, 0.95, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, atr_len, drop_atr, close_pos, vol_mult, hold_bars):
    eps = 1e-9

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_prev = atr.shift(1)

    drop_ratio = (prev_close - low) / (atr_prev + eps)

    bar_range = high - low
    close_position = (close - low) / (bar_range + eps)

    vol_ma = volume.rolling(window=20, min_periods=20).mean()
    vol_ma_prev = vol_ma.shift(1)
    vol_ratio = volume / (vol_ma_prev + eps)

    # Identificar la última barra de cada sesión regular (por fecha calendario)
    session_date = pd.Series(df.index.date, index=df.index)
    is_last_bar_of_session = session_date != session_date.shift(-1)
    # La comparación con shift(-1) es solo para ETIQUETAR estructuralmente
    # cuál es la última barra observada de cada día (metadato de calendario,
    # no información de precio futuro); no se usa ningún valor de precio,
    # volumen o retorno posterior a la barra actual.
    is_last_bar_of_session = is_last_bar_of_session.fillna(False)

    out = pd.DataFrame(
        {
            "atr_prev": atr_prev,
            "prev_close": prev_close,
            "drop_ratio": drop_ratio,
            "close_position": close_position,
            "vol_ratio": vol_ratio,
            "is_last_bar_of_session": is_last_bar_of_session.astype(bool),
        },
        index=df.index,
    )

    return out


def generate_signals(df, atr_len, drop_atr, close_pos, vol_mult, hold_bars):
    ind = indicators(df, atr_len, drop_atr, close_pos, vol_mult, hold_bars)

    close = df["close"]
    low = df["low"]

    valid = ind["atr_prev"].notna() & ind["prev_close"].notna() & ind["vol_ratio"].notna()

    cond_drop = ind["drop_ratio"] >= drop_atr
    cond_close_pos = ind["close_position"] >= close_pos
    cond_vol = ind["vol_ratio"] >= vol_mult
    cond_not_last = ~ind["is_last_bar_of_session"]

    entries = valid & cond_drop & cond_close_pos & cond_vol & cond_not_last
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(entries.values)[0]

    for pos in entry_idx_positions:
        prev_close_at_entry = ind["prev_close"].iloc[pos]
        session_day_at_entry = df.index[pos].date()

        target_pos = min(pos + hold_bars, n - 1)

        exit_pos = target_pos
        for j in range(pos + 1, target_pos + 1):
            # salida forzada si cambia de sesión (última barra regular del día de entrada)
            if df.index[j].date() != session_day_at_entry:
                exit_pos = j - 1 if j - 1 > pos else j
                break
            if close.iloc[j] > prev_close_at_entry:
                exit_pos = j
                break
            # si es la última barra observada de esa sesión, forzar salida ahí
            if ind["is_last_bar_of_session"].iloc[j]:
                exit_pos = j
                break

        exit_pos = min(max(exit_pos, pos + 1), n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits