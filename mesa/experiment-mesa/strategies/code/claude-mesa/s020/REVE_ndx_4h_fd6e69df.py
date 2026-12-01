import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dist_pct": (0.4, 2.2, "float"),
    "stop_pct": (0.8, 3.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def _broker_hour(df):
    return df.index.hour


def _anchor_series(df):
    # anchor_t = close de la ultima barra de hora de broker 20 ya cerrada
    # antes de la barra t, localizada por busqueda explicita hacia atras
    # (no por un desplazamiento posicional fijo, para no cruzar fin de semana).
    hour = _broker_hour(df)
    is_h20 = hour == 20
    close = df["close"]

    # valor de close solo en las barras de hora 20, NaN en el resto
    h20_close = close.where(is_h20)
    # ultima observacion de hora-20 conocida hasta (e incluyendo) la barra anterior:
    # desplazamos una barra para no usar la propia barra t si t fuese de hora 20,
    # y luego propagamos hacia adelante el ultimo valor visto (solo pasado).
    anchor = h20_close.shift(1).ffill()
    return anchor


def indicators(df, dist_pct, stop_pct, hold_bars):
    anchor = _anchor_series(df)
    close = df["close"]

    dist_from_anchor_pct = (close - anchor) / anchor * 100.0

    out = pd.DataFrame(index=df.index)
    out["anchor"] = anchor
    out["dist_from_anchor_pct"] = dist_from_anchor_pct
    out["entry_threshold_pct"] = -float(dist_pct)
    return out


def generate_signals(df, dist_pct, stop_pct, hold_bars):
    close = df["close"]
    hour = _broker_hour(df)
    n = len(df)

    anchor = _anchor_series(df)
    dist_from_anchor_pct = (close - anchor) / anchor * 100.0

    valid_hour_entry = (hour == 16) | (hour == 20)
    below_anchor = close <= (anchor * (1 - float(dist_pct) / 100.0))
    anchor_valid = anchor.notna()

    entry_cond = valid_hour_entry & below_anchor & anchor_valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    anchor_vals = anchor.values
    hour_vals = hour.values
    entry_cond_vals = entry_cond.values

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    hb = int(hold_bars)
    sp = float(stop_pct)

    i = 0
    while i < n:
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
        else:
            # evaluar condicion de salida en barra i (solo si no es la barra de entrada)
            if i > entry_idx:
                bars_since_entry = i - entry_idx
                a = anchor_vals[i]
                cond_target = (not np.isnan(a)) and (close_vals[i] >= a)
                cond_stop = close_vals[i] <= entry_price * (1 - sp / 100.0)
                cond_time = bars_since_entry >= hb

                if cond_target or cond_stop or cond_time:
                    if hour_vals[i] != 0:
                        exits.iloc[i] = True
                        in_position = False
                        entry_price = np.nan
                        entry_idx = -1
                    else:
                        # posponer la salida a la barra de las 04:00 (siguiente barra),
                        # si existe
                        if i + 1 < n:
                            exits.iloc[i + 1] = True
                            in_position = False
                            entry_price = np.nan
                            entry_idx = -1
                            i += 1
        i += 1

    return entries, exits