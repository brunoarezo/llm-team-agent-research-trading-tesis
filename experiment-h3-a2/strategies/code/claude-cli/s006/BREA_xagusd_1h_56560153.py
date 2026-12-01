import pandas as pd
import numpy as np

ATR_PERIOD = 20  # ventana fija del ATR usado en el stop inicial

PARAM_SPACE = {
    "donchian_entry_period": (30, 90, "int"),
    "donchian_exit_period": (10, 35, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "upper_pct": (0.5, 0.9, "float"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, donchian_entry_period, donchian_exit_period, vol_mult, upper_pct, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de entrada: máximo de los 'high' de las N barras previas, excluyendo la actual
    h_entry_channel = high.shift(1).rolling(donchian_entry_period).max()

    # Canal de salida: mínimo de los 'low' de las M barras previas, excluyendo la actual
    l_exit_channel = low.shift(1).rolling(donchian_exit_period).min()

    # Media móvil de volumen y ratio respecto al volumen de la barra actual (ya cerrada)
    vol_ma = volume.rolling(donchian_entry_period).mean()
    volume_ratio = volume / vol_ma

    # Posición del cierre dentro del rango de la propia barra (0 = low, 1 = high)
    bar_range = (high - low).replace(0, np.nan)
    range_position = (close - low) / bar_range

    # ATR clásico (True Range suavizado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_PERIOD).mean()

    out = pd.DataFrame(
        {
            "h_entry_channel": h_entry_channel,
            "l_exit_channel": l_exit_channel,
            "vol_ma": vol_ma,
            "volume_ratio": volume_ratio,
            "range_position": range_position,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_entry_period, donchian_exit_period, vol_mult, upper_pct, atr_mult):
    ind = indicators(df, donchian_entry_period, donchian_exit_period, vol_mult, upper_pct, atr_mult)

    close = df["close"].values
    h_entry = ind["h_entry_channel"].values
    l_exit = ind["l_exit_channel"].values
    vol_ratio = ind["volume_ratio"].values
    range_pos = ind["range_position"].values
    atr = ind["atr"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            valid = (
                not np.isnan(h_entry[i])
                and not np.isnan(vol_ratio[i])
                and not np.isnan(range_pos[i])
                and not np.isnan(atr[i])
            )
            if (
                valid
                and close[i] > h_entry[i]
                and vol_ratio[i] > vol_mult
                and range_pos[i] >= upper_pct
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
        else:
            channel_exit = (not np.isnan(l_exit[i])) and close[i] < l_exit[i]
            stop_exit = (not np.isnan(entry_atr)) and close[i] < (entry_price - atr_mult * entry_atr)
            if channel_exit or stop_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s