import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "k_exit": (0.2, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
    "vol_lookback": (10, 60, "int"),
}


def indicators(df, n_vol, k_entry, k_exit, hold_bars, vol_lookback):
    close = df["close"]
    volume = df["volume"]

    r_close = close.pct_change()

    sigma = r_close.rolling(window=n_vol, min_periods=n_vol).std()

    vol_median = volume.rolling(window=vol_lookback, min_periods=vol_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["r_close"] = r_close
    out["sigma"] = sigma
    out["vol_median"] = vol_median
    out["volume"] = volume
    out["entry_threshold"] = -k_entry * sigma
    out["exit_threshold"] = k_exit * sigma
    return out


def generate_signals(df, n_vol, k_entry, k_exit, hold_bars, vol_lookback):
    close = df["close"]
    volume = df["volume"]

    r_close = close.pct_change()
    sigma = r_close.rolling(window=n_vol, min_periods=n_vol).std()
    vol_median = volume.rolling(window=vol_lookback, min_periods=vol_lookback).median()

    # Condiciones evaluadas con la barra ya cerrada (r_close, sigma, vol_median
    # usan solo información hasta la barra actual, sin desplazamientos futuros).
    fall_condition = r_close < (-k_entry * sigma)
    volume_condition = volume > vol_median
    valid = sigma.notna() & vol_median.notna()

    entries = fall_condition & volume_condition & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_close = close.iloc[i]
        entry_sigma = sigma.iloc[i]

        if pd.isna(entry_sigma):
            continue

        exit_price_level = entry_close * (1.0 + k_exit * entry_sigma)

        time_exit_idx = i + hold_bars
        if time_exit_idx >= n:
            time_exit_idx = n - 1

        # Busca salida anticipada por recuperación de precio dentro de la
        # ventana de holding, usando solo barras posteriores a la entrada.
        early_exit_idx = None
        end_search = min(i + hold_bars, n - 1)
        for j in range(i + 1, end_search + 1):
            if close.iloc[j] >= exit_price_level:
                early_exit_idx = j
                break

        final_exit_idx = early_exit_idx if early_exit_idx is not None else time_exit_idx
        exits.iloc[final_exit_idx] = True

    return entries, exits