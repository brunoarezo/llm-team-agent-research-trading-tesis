import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_act": (10, 60, "int"),
    "k_ret": (0.3, 3.0, "float"),
    "std_window": (30, 150, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, lookback_act, k_ret, std_window, hold_bars):
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    # Actividad de tics: volumen máximo dentro de una ventana móvil que
    # termina en la barra actual (sin mirar al futuro).
    vol_rolling_max = volume.rolling(window=lookback_act, min_periods=lookback_act).max()
    is_max_activity = (volume >= vol_rolling_max) & vol_rolling_max.notna()

    # Retorno de barra a barra y su dispersión reciente.
    ret_bar = close.pct_change()
    ret_std = ret_bar.rolling(window=std_window, min_periods=std_window).std()
    ret_threshold = -k_ret * ret_std

    is_down_bar = close < open_
    is_extreme_down = ret_bar < ret_threshold

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_midweek = ~dow.isin([0, 4])  # excluye lunes (0) y viernes (4)

    signal_raw = (
        is_max_activity.fillna(False)
        & is_down_bar.fillna(False)
        & is_extreme_down.fillna(False)
        & is_midweek.fillna(False)
    )

    out = pd.DataFrame(index=df.index)
    out["tick_volume"] = volume
    out["vol_rolling_max"] = vol_rolling_max
    out["ret_bar"] = ret_bar
    out["ret_std"] = ret_std
    out["ret_threshold"] = ret_threshold
    out["is_max_activity"] = is_max_activity.astype(float)
    out["is_down_bar"] = is_down_bar.astype(float)
    out["is_midweek"] = is_midweek.astype(float)
    out["signal_raw"] = signal_raw.astype(float)
    return out


def generate_signals(df, lookback_act, k_ret, std_window, hold_bars):
    ind = indicators(df, lookback_act, k_ret, std_window, hold_bars)
    signal_raw = ind["signal_raw"].astype(bool)

    open_ = df["open"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    signal_open = np.nan
    bars_in_pos = 0

    for i in range(1, n):
        if not in_position:
            # La señal se confirma con la barra ya cerrada i-1;
            # la entrada se ejecuta en la apertura de la barra i.
            if bool(signal_raw.iloc[i - 1]):
                entries.iloc[i] = True
                in_position = True
                signal_open = open_.iloc[i - 1]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            recovered = close.iloc[i] > signal_open
            time_exit = bars_in_pos >= hold_bars
            if recovered or time_exit:
                exits.iloc[i] = True
                in_position = False
                signal_open = np.nan
                bars_in_pos = 0

    return entries, exits