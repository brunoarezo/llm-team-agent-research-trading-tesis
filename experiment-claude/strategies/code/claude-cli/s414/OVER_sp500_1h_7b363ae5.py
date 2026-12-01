import pandas as pd
import numpy as np

# Cortes fijos de la ventana de contado de EE.UU. (no son parámetros libres:
# son una convención de calendario, no un hiperparámetro a optimizar).
SESSION_FIRST_HOUR = 9   # barra 9:00-10:00 -> contiene la apertura de contado (9:30)
SESSION_LAST_HOUR = 15   # barra 15:00-16:00 -> su cierre es el cierre de contado (16:00)

PARAM_SPACE = {
    "day_ret_thresh": (0.0, 0.015, "float"),
    "vol_len": (3, 21, "int"),
    "vol_cap": (1.0, 4.0, "float"),
    "take_pct": (0.001, 0.015, "float"),
}


def indicators(df, day_ret_thresh, vol_len, vol_cap, take_pct):
    hour = df.index.hour
    day = df.index.normalize()

    is_first = pd.Series(hour == SESSION_FIRST_HOUR, index=df.index)
    is_last = pd.Series(hour == SESSION_LAST_HOUR, index=df.index)

    # Open de la primera barra de contado del día, propagado (ffill) solo
    # dentro del mismo día y únicamente hacia adelante en el tiempo: no usa
    # información posterior a la barra actual.
    day_open_raw = df["open"].where(is_first)
    day_open = day_open_raw.groupby(day).ffill()

    day_ret = df["close"] / day_open - 1.0

    ret = df["close"].pct_change()
    vol = ret.rolling(vol_len).std()
    vol_median = vol.rolling(250).median()

    vol_ok = vol <= (vol_cap * vol_median)

    raw_entry = is_last & (day_ret < -day_ret_thresh) & vol_ok.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_first"] = is_first
    out["is_last"] = is_last
    out["day_open"] = day_open
    out["day_ret"] = day_ret
    out["ret"] = ret
    out["vol"] = vol
    out["vol_median"] = vol_median
    out["vol_threshold"] = vol_cap * vol_median
    out["raw_entry"] = raw_entry
    return out


def generate_signals(df, day_ret_thresh, vol_len, vol_cap, take_pct):
    ind = indicators(df, day_ret_thresh, vol_len, vol_cap, take_pct)

    n = len(df)
    entry_arr = ind["raw_entry"].fillna(False).to_numpy()
    is_first_arr = ind["is_first"].to_numpy()
    highs = df["high"].to_numpy()
    closes = df["close"].to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = np.nan

    for i in range(n):
        if in_pos:
            # Take-profit intranoche: si el máximo de la barra ya supera
            # take_pct de recorrido a favor desde el precio de entrada,
            # se sale ahí mismo sin esperar a la apertura siguiente.
            if (highs[i] / entry_price - 1.0) >= take_pct:
                exits_out[i] = True
                in_pos = False
                continue
            # Salida por defecto: apertura (primera barra) de la siguiente
            # ventana de contado de EE.UU.
            if is_first_arr[i]:
                exits_out[i] = True
                in_pos = False
                continue

        if (not in_pos) and entry_arr[i]:
            entries_out[i] = True
            in_pos = True
            entry_price = closes[i]

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits