import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (10, 60, "int"),        # ventana para ATR y volumen medio de tics
    "v_mult": (1.2, 4.0, "float"),     # umbral de ratio volumen/tics vs su media (proxy percentil ~90)
    "r_mult": (0.5, 3.0, "float"),     # umbral de retorno normalizado por ATR para marcar capitulación
    "hold_bars": (2, 24, "int"),       # barras máximas en posición
    "inval_atr_mult": (0.1, 1.5, "float"),  # múltiplo de ATR bajo el mínimo de capitulación para invalidar
}


def indicators(df, vol_win, v_mult, r_mult, hold_bars, inval_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(vol_win, min_periods=vol_win).mean()
    vol_mean = volume.rolling(vol_win, min_periods=vol_win).mean()
    v_ratio = volume / vol_mean

    ret = close - prev_close
    r_norm = ret / atr

    capitulation = (v_ratio > v_mult) & (r_norm < -r_mult)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["v_ratio"] = v_ratio
    out["r_norm"] = r_norm
    out["capitulation"] = capitulation.astype(float)
    return out


def generate_signals(df, vol_win, v_mult, r_mult, hold_bars, inval_atr_mult):
    ind = indicators(df, vol_win, v_mult, r_mult, hold_bars, inval_atr_mult)

    capitulation = ind["capitulation"].fillna(0).astype(bool)
    atr = ind["atr"]
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Barra de capitulación conocida al cierre de t; se evalúa en t+1 con datos
    # ya conocidos en t+1 (low actual vs low de la barra anterior).
    cap_prev = capitulation.shift(1).fillna(False)
    low_prev = low.shift(1)
    entry_candidate = cap_prev & (low >= low_prev)

    cap_low = low.shift(1)
    cap_high = high.shift(1)
    cap_atr = atr.shift(1)

    n = len(df)
    idx = df.index

    ec = entry_candidate.values
    cl = close.values
    caplow = cap_low.values
    caphigh = cap_high.values
    capatr = cap_atr.values

    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    bars_in_pos = 0
    stop_level = None
    target_level = None

    for i in range(n):
        if not in_position:
            if ec[i] and not np.isnan(caplow[i]) and not np.isnan(capatr[i]):
                entries_list[i] = True
                in_position = True
                bars_in_pos = 0
                target_level = (caplow[i] + caphigh[i]) / 2.0
                stop_level = caplow[i] - inval_atr_mult * capatr[i]
        else:
            bars_in_pos += 1
            exit_now = False
            if cl[i] >= target_level:
                exit_now = True
            elif cl[i] < stop_level:
                exit_now = True
            elif bars_in_pos >= hold_bars:
                exit_now = True

            if exit_now:
                exits_list[i] = True
                in_position = False
                bars_in_pos = 0
                stop_level = None
                target_level = None

    entries = pd.Series(entries_list, index=idx)
    exits = pd.Series(exits_list, index=idx)
    return entries, exits