import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_debil": (0.5, 3.0, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (1, 8, "int"),
    "bars_per_session": (5, 8, "int"),
}


def indicators(df, k_debil, k_vol, n_vol, hold_bars, bars_per_session):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_std = ret.rolling(n_vol, min_periods=n_vol).std()
    vol_avg = volume.rolling(n_vol, min_periods=n_vol).mean()

    # posición dentro de la sesión: se asume que cada sesión tiene
    # `bars_per_session` barras de 1h y que el df ya viene en orden temporal
    bar_idx_in_session = np.arange(len(df)) % bars_per_session
    is_last_bar = pd.Series(bar_idx_in_session == (bars_per_session - 1), index=df.index)

    weak_magnitude = ret.abs() / vol_std.replace(0, np.nan)
    vol_ratio = volume / vol_avg.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_std"] = vol_std
    out["vol_avg"] = vol_avg
    out["weak_magnitude"] = weak_magnitude
    out["vol_ratio"] = vol_ratio
    out["is_last_bar"] = is_last_bar
    out["bar_idx_in_session"] = bar_idx_in_session
    return out


def generate_signals(df, k_debil, k_vol, n_vol, hold_bars, bars_per_session):
    close = df["close"]
    ind = indicators(df, k_debil, k_vol, n_vol, hold_bars, bars_per_session)

    ret = ind["ret"]
    is_last_bar = ind["is_last_bar"]

    debil_condition = (ret < 0) & (ret.abs() > k_debil * ind["vol_std"])
    vol_condition = ind["vol_ratio"] > k_vol

    entry_signal = is_last_bar & debil_condition & vol_condition
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    bar_idx = ind["bar_idx_in_session"].values
    close_vals = close.values

    in_position = False
    entry_pos = -1
    prev_session_close_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                # cierre de la sesión previa a la entrada = close de la barra
                # justo anterior a la última barra de la sesión que acaba de cerrar
                # es decir, el close de la barra actual es el cierre de sesión de
                # referencia; buscamos el cierre de la sesión anterior a esta:
                # la barra `bars_per_session` posiciones atrás en la misma fase
                prev_idx = i - bars_per_session
                if prev_idx >= 0:
                    prev_session_close_at_entry = close_vals[prev_idx]
                else:
                    prev_session_close_at_entry = close_vals[i]
        else:
            bars_since_entry = i - entry_pos
            # salida por objetivo de tiempo (barra hold_bars de la sesión siguiente)
            time_exit = bars_since_entry >= hold_bars
            # salida anticipada si el precio supera el cierre de la sesión previa
            price_exit = False
            if not np.isnan(prev_session_close_at_entry):
                price_exit = close_vals[i] > prev_session_close_at_entry

            if time_exit or price_exit:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1
                prev_session_close_at_entry = np.nan

    return entries, exits