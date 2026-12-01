import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 30, "int"),
    "k_caida": (1.0, 3.5, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
    "prot_mult": (0.2, 1.5, "float"),
}


def indicators(df, n_atr, k_caida, mult_vol, hold_max, prot_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    rechazo = (close - low)
    caida_cuerpo = (open_ - close)
    caida_normalizada = caida_cuerpo / atr.replace(0, np.nan)

    vol_media = volume.rolling(window=50, min_periods=50).mean()
    vol_ratio = volume / vol_media.replace(0, np.nan)

    capitulacion = (
        (rechazo > 0)
        & (caida_normalizada >= k_caida)
        & (vol_ratio >= mult_vol)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rechazo"] = rechazo
    out["caida_normalizada"] = caida_normalizada
    out["vol_ratio"] = vol_ratio
    out["capitulacion"] = capitulacion
    out["cap_high"] = high.where(capitulacion)
    out["cap_low"] = low.where(capitulacion)
    return out


def generate_signals(df, n_atr, k_caida, mult_vol, hold_max, prot_mult):
    ind = indicators(df, n_atr, k_caida, mult_vol, hold_max, prot_mult)
    atr = ind["atr"]
    capitulacion = ind["capitulacion"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr_arr = atr.to_numpy()
    cap_arr = capitulacion.to_numpy()

    in_position = False
    bars_in_trade = 0
    target_high = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            if close[i] > target_high:
                exit_now = True

            if not np.isnan(stop_level) and close[i] < stop_level:
                exit_now = True

            if bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                target_high = np.nan
                stop_level = np.nan
                bars_in_trade = 0
                continue

        if not in_position and cap_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            target_high = high[i]
            a = atr_arr[i]
            if not np.isnan(a):
                stop_level = low[i] - prot_mult * a
            else:
                stop_level = np.nan

    return entries, exits