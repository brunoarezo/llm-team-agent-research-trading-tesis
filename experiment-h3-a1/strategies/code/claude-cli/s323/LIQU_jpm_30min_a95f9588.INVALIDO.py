import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 20, "int"),
    "decile_thresh": (0.05, 0.4, "float"),
}


def indicators(df, vol_n, k_sigma, vol_mult, hold_max, decile_thresh):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    ret = close.pct_change()

    # std / mediana calculadas SOLO con barras previas (shift(1)) para que la
    # propia barra extrema no infle su propio umbral y anule la señal.
    roll_std = ret.rolling(vol_n).std().shift(1)
    roll_vol_median = volume.rolling(vol_n).median().shift(1)

    ret_threshold = -k_sigma * roll_std
    vol_threshold = vol_mult * roll_vol_median

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["ret"] = ret
    out["roll_std"] = roll_std
    out["ret_threshold"] = ret_threshold
    out["volume"] = volume
    out["roll_vol_median"] = roll_vol_median
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, vol_n, k_sigma, vol_mult, hold_max, decile_thresh):
    ind = indicators(df, vol_n, k_sigma, vol_mult, hold_max, decile_thresh)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Estructura de sesiones: información de calendario (no de precio), por
    # lo que comparar con la barra siguiente aquí no filtra datos futuros
    # de mercado, solo la hora de cierre de la sesión, que es conocida de
    # antemano.
    session_id = pd.Series(df.index.normalize(), index=df.index)
    next_session_id = session_id.shift(-1)
    is_last_of_session = (session_id != next_session_id) | next_session_id.isna()

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    close_pos = ind["close_pos"].to_numpy()
    ret = ind["ret"].to_numpy()
    ret_threshold = ind["ret_threshold"].to_numpy()
    volume = ind["volume"].to_numpy()
    vol_threshold = ind["vol_threshold"].to_numpy()
    last_bar = is_last_of_session.to_numpy()

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if close[i] > entry_high:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif last_bar[i]:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
            continue

        # No entrar en la última barra de la sesión (evita el gap overnight)
        if last_bar[i]:
            continue

        cp = close_pos[i]
        rt = ret_threshold[i]
        vt = vol_threshold[i]

        cond_pos = (not np.isnan(cp)) and cp < decile_thresh
        cond_ret = (not np.isnan(rt)) and ret[i] < rt
        cond_vol = (not np.isnan(vt)) and volume[i] > vt

        if cond_pos and cond_ret and cond_vol:
            entries.iloc[i] = True
            in_position = True
            entry_high = high[i]
            bars_held = 0

    return entries, exits