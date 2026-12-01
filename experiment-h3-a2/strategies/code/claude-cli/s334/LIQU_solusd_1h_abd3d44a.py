import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (4, 24, "int"),
    "n_vol": (24, 168, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, n_caida, n_vol, k_sigma, hold_bars):
    close = df["close"]
    ret = close.pct_change()

    # Retorno acumulado de las últimas n_caida barras (usa solo datos hasta la barra actual)
    cum_ret = close.pct_change(periods=n_caida)

    # Desviación estándar de retornos sobre n_vol barras (rolling, no centrado)
    vol_std = ret.rolling(window=n_vol, min_periods=n_vol).std()

    # Umbral de sobreextensión bajista
    threshold = -k_sigma * vol_std

    # Ventana de libro delgado: sábado (5) o domingo (6)
    is_weekend = df.index.dayofweek.isin([5, 6])
    is_weekend = pd.Series(is_weekend, index=df.index)

    # Volumen relativo: volumen de tics de la barra vs mediana móvil de n_vol barras
    vol_median = df["volume"].rolling(window=n_vol, min_periods=n_vol).median()

    # Máximo de las n_caida barras previas de la caída (rolling, no centrado, no incluye la barra actual)
    rolling_max_drawdown = close.rolling(window=n_caida, min_periods=n_caida).max()

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["vol_std"] = vol_std
    out["threshold"] = threshold
    out["is_weekend"] = is_weekend.astype(float)
    out["volume"] = df["volume"]
    out["vol_median"] = vol_median
    out["rolling_max_drawdown"] = rolling_max_drawdown

    return out


def generate_signals(df, n_caida, n_vol, k_sigma, hold_bars):
    ind = indicators(df, n_caida, n_vol, k_sigma, hold_bars)
    close = df["close"]

    overextended = ind["cum_ret"] < ind["threshold"]
    thin_book = ind["is_weekend"] > 0.5
    high_volume = ind["volume"] > ind["vol_median"]

    entries = overextended & thin_book & high_volume
    entries = entries.fillna(False)

    # Salida por tiempo (hold_bars) o si el cierre supera el máximo de las n_caida barras de la caída
    exit_by_recovery = close > ind["rolling_max_drawdown"]
    exit_by_recovery = exit_by_recovery.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        time_exit_pos = pos + hold_bars
        # buscamos la primera barra posterior a la entrada donde se cumpla la recuperación,
        # limitando la búsqueda a la ventana de hold_bars
        window_end = min(time_exit_pos, n - 1)
        recovery_window = exit_by_recovery.iloc[pos + 1: window_end + 1]
        recovery_idx = recovery_window[recovery_window].index

        if len(recovery_idx) > 0:
            exits.loc[recovery_idx[0]] = True
        elif time_exit_pos < n:
            exits.iloc[time_exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits