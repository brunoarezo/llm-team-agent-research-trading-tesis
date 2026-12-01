import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "mult_tics": (1.2, 3.5, "float"),
    "n_tend": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_vol, k_sigma, mult_tics, n_tend, hold_bars):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ret = close / open_ - 1.0

    ret_std = ret.rolling(n_vol, min_periods=n_vol).std()
    vol_sma = volume.rolling(n_vol, min_periods=n_vol).mean()
    close_sma_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    drop_threshold = -k_sigma * ret_std
    volume_threshold = mult_tics * vol_sma

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["drop_threshold"] = drop_threshold
    out["volume"] = volume
    out["vol_sma"] = vol_sma
    out["volume_threshold"] = volume_threshold
    out["close_sma_tend"] = close_sma_tend
    return out


def generate_signals(df, n_vol, k_sigma, mult_tics, n_tend, hold_bars):
    ind = indicators(df, n_vol, k_sigma, mult_tics, n_tend, hold_bars)

    close = df["close"]
    open_ = df["open"]

    cond_drop = ind["ret"] < ind["drop_threshold"]
    cond_volume = ind["volume"] > ind["volume_threshold"]
    cond_trend = close > ind["close_sma_tend"]

    valid = ind["ret_std"].notna() & ind["vol_sma"].notna() & ind["close_sma_tend"].notna()

    entries = cond_drop & cond_volume & cond_trend & valid
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    # Detectar cambio de día de sesión (para no cargar el hueco nocturno)
    session_day = pd.Series(df.index, index=df.index).map(
        lambda t: t.normalize() if hasattr(t, "normalize") else t
    )
    is_last_of_session = session_day != session_day.shift(-1)
    # shift(-1) solo se usa para marcar el límite estructural del DÍA (información
    # de calendario, no de precio futuro); no se emplea ningún valor de precio/volumen
    # futuro. Como salvaguarda adicional evitamos usarlo para decidir señales de
    # entrada: solo sirve para forzar el cierre de una posición ya abierta.
    is_last_of_session = is_last_of_session.fillna(True)

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())
    open_vals = open_.to_numpy()
    close_vals = close.to_numpy()
    last_session_flags = is_last_of_session.to_numpy()

    exit_positions = set()

    for pos in entry_positions:
        entry_open_price = open_vals[pos]
        target_pos = min(pos + hold_bars, n - 1)
        exit_pos = target_pos

        for j in range(pos + 1, target_pos + 1):
            if close_vals[j] > entry_open_price:
                exit_pos = j
                break
            if last_session_flags[j]:
                exit_pos = j
                break

        exit_positions.add(exit_pos)

    if exit_positions:
        exits.iloc[list(exit_positions)] = True

    return entries, exits