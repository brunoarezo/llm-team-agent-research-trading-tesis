import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (11, 15, "int"),
    "hora_fin": (18, 22, "int"),
    "n_vol": (10, 40, "int"),
    "k_sigma": (1.2, 3.0, "float"),
    "hold_bars": (4, 10, "int"),
}


def indicators(df, hora_ini, hora_fin, n_vol, k_sigma, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    # desviacion tipica de retornos, calculada con barras cerradas anteriores
    # (shift(1) evita usar el propio retorno de la barra en curso)
    vol = ret.rolling(n_vol).std().shift(1)

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng  # posicion del cierre dentro de su propio rango

    hour = df.index.hour
    in_window = pd.Series(
        np.where(hora_ini <= hora_fin,
                 (hour >= hora_ini) & (hour <= hora_fin),
                 (hour >= hora_ini) | (hour <= hora_fin)),
        index=df.index,
    )

    excess_down = (-ret) > (k_sigma * vol)
    session_id = df.index.normalize()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_ref"] = vol
    out["close_pos"] = close_pos
    out["in_window"] = in_window
    out["excess_down"] = excess_down
    out["session_id"] = session_id
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, hora_ini, hora_fin, n_vol, k_sigma, hold_bars):
    ind = indicators(df, hora_ini, hora_fin, n_vol, k_sigma, hold_bars)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = (
        ind["in_window"]
        & ind["excess_down"]
        & (ind["close_pos"] < 0.35)
        & ind["vol_ref"].notna()
    )

    n = len(df)
    idx = df.index
    session = ind["session_id"].values
    entry_sig_arr = entry_signal.values
    low_arr = low.values
    high_arr = high.values
    close_arr = close.values

    in_position = False
    pos_entry_i = -1
    signal_low = np.nan
    signal_mid = np.nan
    signal_high = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_sig_arr[i]:
                # entrar en la barra siguiente a la señal (barra cerrada -> ejecucion posterior)
                # aqui usamos la propia barra de señal como referencia y abrimos en i mismo
                # solo si no es la ultima barra de la sesion (se necesita al menos 1 barra para salir)
                entries.iloc[i] = True
                in_position = True
                pos_entry_i = i
                signal_low = low_arr[i]
                signal_high = high_arr[i]
                signal_mid = (signal_low + signal_high) / 2.0
                stop_level = signal_low - k_sigma * ind["vol_ref"].iloc[i] * close_arr[i]
                bars_held = 0
        else:
            bars_held += 1
            same_session = session[i] == session[pos_entry_i]
            hit_target = close_arr[i] >= signal_mid
            hit_stop = close_arr[i] < stop_level
            timeout = bars_held >= hold_bars
            end_of_session = not same_session

            if hit_target or hit_stop or timeout or end_of_session:
                exits.iloc[i] = True
                in_position = False
                pos_entry_i = -1

    return entries, exits