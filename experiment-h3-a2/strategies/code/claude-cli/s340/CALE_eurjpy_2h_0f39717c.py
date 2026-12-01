import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 20, "int"),
    "ma_len": (10, 80, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_len": (3, 20, "int"),
}


def indicators(df, hora_inicio, ma_len, hold_bars, stop_len):
    close = df["close"]
    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    stop_level = df["low"].shift(1).rolling(stop_len, min_periods=stop_len).min()

    dow = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    hora_fin = (hora_inicio + 2) % 24
    if hora_inicio < hora_fin:
        en_ventana_hora = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        en_ventana_hora = (hour >= hora_inicio) | (hour < hora_fin)

    dia_valido = dow.isin([1, 2])
    ventana = (dia_valido & en_ventana_hora).astype(float)

    filtro_estructural = (close.shift(1) > ma.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["stop_level"] = stop_level
    out["ventana"] = ventana
    out["filtro_estructural"] = filtro_estructural
    out["dow"] = dow.astype(float)
    return out


def generate_signals(df, hora_inicio, ma_len, hold_bars, stop_len):
    ind = indicators(df, hora_inicio, ma_len, hold_bars, stop_len)
    n = len(df)
    close = df["close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ventana = ind["ventana"].astype(bool)
    filtro_ok = ind["filtro_estructural"].astype(bool)
    stop_level = ind["stop_level"]
    dow = df.index.dayofweek

    candidata = ventana & filtro_ok

    fecha = df.index.normalize()
    ya_entro_hoy = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_stop = np.nan
    last_entry_date = None

    dates = fecha.values
    idx_vals = df.index

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = close.iloc[i] < entry_stop if not np.isnan(entry_stop) else False
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_stop = np.nan
            continue

        if candidata.iloc[i]:
            today = dates[i]
            if last_entry_date is None or today != last_entry_date:
                sl = stop_level.iloc[i]
                if not np.isnan(sl):
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_stop = sl
                    last_entry_date = today

    return entries, exits