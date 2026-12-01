import pandas as pd
import numpy as np

PARAM_SPACE = {
    "c": (0.60, 0.90, "float"),
    "N": (20, 80, "int"),
    "h": (6, 30, "int"),
}


def indicators(df, c, N, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = (high - low) / close

    # mediana de tr sobre las N barras que terminan en t-3 (excluye el bloque de compresion t-1,t-2 y la barra t)
    med_tr = tr.shift(3).rolling(window=N, min_periods=N).median()

    tr1 = tr.shift(1)
    tr2 = tr.shift(2)

    high1 = high.shift(1)
    high2 = high.shift(2)
    low1 = low.shift(1)
    low2 = low.shift(2)

    box_high = pd.concat([high1, high2], axis=1).max(axis=1)
    box_low = pd.concat([low1, low2], axis=1).min(axis=1)

    comprimido = (tr1 < c * med_tr) & (tr2 < c * med_tr)
    escape = close > box_high

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["med_tr"] = med_tr
    out["tr1"] = tr1
    out["tr2"] = tr2
    out["box_high"] = box_high
    out["box_low"] = box_low
    out["comprimido"] = comprimido.astype(float)
    out["escape"] = escape.astype(float)
    return out


def generate_signals(df, c, N, h):
    ind = indicators(df, c, N, h)
    close = df["close"]

    comprimido = ind["comprimido"] > 0.5
    escape = ind["escape"] > 0.5
    box_high = ind["box_high"]
    box_low = ind["box_low"]

    raw_signal = comprimido & escape & box_high.notna() & box_low.notna()

    if "hour" in df.columns:
        hour = df["hour"]
    else:
        try:
            hour = pd.Series(df.index.hour, index=df.index)
        except Exception:
            hour = pd.Series(np.nan, index=df.index)

    is_h0 = hour == 0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    entry_box_high = np.nan
    entry_box_low = np.nan

    pos_idx = np.arange(n)
    close_arr = close.values
    raw_signal_arr = raw_signal.values
    is_h0_arr = is_h0.values if is_h0.notna().all() or True else is_h0.values
    box_high_arr = box_high.values
    box_low_arr = box_low.values

    i = 0
    while i < n:
        if not in_position:
            if raw_signal_arr[i] and not bool(is_h0_arr[i]) if not pd.isna(is_h0_arr[i]) else False:
                pass
            # abrir posicion: senal valida y no es hour=0
            can_open = bool(raw_signal_arr[i]) and not bool(is_h0_arr[i])
            if can_open:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
                entry_box_high = box_high_arr[i]
                entry_box_low = box_low_arr[i]
        else:
            bars_in_position += 1
            mechanism_exit = close_arr[i] < entry_box_high
            hard_stop = close_arr[i] < entry_box_low
            time_stop = bars_in_position >= h

            should_exit = mechanism_exit or hard_stop or time_stop

            if should_exit:
                if bool(is_h0_arr[i]):
                    # diferir al cierre de la barra hour=4 siguiente
                    j = i + 1
                    while j < n and not (
                        close_arr[j] < entry_box_high
                        or close_arr[j] < entry_box_low
                        or True
                    ):
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                        in_position = False
                        entry_box_high = np.nan
                        entry_box_low = np.nan
                        i = j
                    else:
                        # no hay barra siguiente: cerrar en la ultima disponible
                        exits.iloc[n - 1] = True
                        in_position = False
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_box_high = np.nan
                    entry_box_low = np.nan
        i += 1

    return entries, exits