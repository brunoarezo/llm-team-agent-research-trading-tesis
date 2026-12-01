import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.005, 0.05, "float"),
    "hora_entrada": (0, 10, "int"),
    "media_win": (10, 150, "int"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, umbral_caida, hora_entrada, media_win, hold_bars):
    close = df["close"]
    idx = df.index

    dow = pd.Series(idx.dayofweek, index=idx)   # 0=lunes ... 6=domingo
    hour = pd.Series(idx.hour, index=idx)

    # Cierre de viernes y de domingo, propagados solo hacia adelante (sin fuga de futuro)
    friday_close_raw = close.where(dow == 4)
    sunday_close_raw = close.where(dow == 6)
    last_friday_close = friday_close_raw.ffill()
    last_sunday_close = sunday_close_raw.ffill()

    ret_finde = last_sunday_close / last_friday_close - 1.0

    sma = close.rolling(media_win, min_periods=media_win).mean()

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["last_friday_close"] = last_friday_close
    out["last_sunday_close"] = last_sunday_close
    out["ret_finde"] = ret_finde
    out["sma"] = sma
    return out


def generate_signals(df, umbral_caida, hora_entrada, media_win, hold_bars):
    ind = indicators(df, umbral_caida, hora_entrada, media_win, hold_bars)

    idx = df.index
    dow = ind["dow"]
    hour = ind["hour"]
    ret_finde = ind["ret_finde"]
    sunday_close = ind["last_sunday_close"]
    sma = ind["sma"]
    close = df["close"]

    is_monday = dow == 0
    hour_ok = hour >= hora_entrada
    candidate = is_monday & hour_ok

    # día calendario para agrupar y detectar la primera barra del lunes que cumple la hora
    day_key = pd.Series(idx.normalize(), index=idx)
    cum_in_day = candidate.groupby(day_key).cumsum()
    is_first_bar = candidate & (cum_in_day == 1)

    condicion_caida = ret_finde < -umbral_caida
    condicion_media = sunday_close < sma

    entry_signal = (is_first_bar & condicion_caida & condicion_media).fillna(False)

    n = len(df)
    entry_vals = entry_signal.to_numpy()
    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            sma_i = sma_vals[i]
            hit_media = (not np.isnan(sma_i)) and (close_vals[i] > sma_i)
            if bars_in_pos >= hold_bars or hit_media:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_vals[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=idx)
    exits = pd.Series(exits_out, index=idx)
    return entries, exits