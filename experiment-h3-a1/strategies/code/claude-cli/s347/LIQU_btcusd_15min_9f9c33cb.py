import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_len": (10, 60, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "wick_mult": (1.2, 4.0, "float"),
    "vol_lookback": (3, 20, "int"),
    "max_hold": (5, 60, "int"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, drop_len, drop_atr, wick_mult, vol_lookback, max_hold):
    atr = _atr(df, 20)

    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # (1) caida previa: cierre de la barra anterior vs su valor drop_len barras atras
    close_shifted = close.shift(1)
    ref_close = close.shift(1 + drop_len)
    drop_magnitude = ref_close - close_shifted
    drop_threshold = drop_atr * atr.shift(1)
    drop_ok = drop_magnitude >= drop_threshold

    # (2) forma de la barra de rechazo
    body = (close - open_).abs()
    lower_wick = np.minimum(open_, close) - low
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    wick_ratio = lower_wick / body.replace(0, np.nan)
    wick_ok = (wick_ratio >= wick_mult) & (close_position >= (2.0 / 3.0))

    # (3) agotamiento de actividad: volumen de la barra de rechazo vs maximo de las
    # vol_lookback barras inmediatamente anteriores a ella (excluyendola)
    prior_max_vol = volume.shift(1).rolling(vol_lookback, min_periods=vol_lookback).max()
    exhaustion_ok = volume < prior_max_vol

    rejection_signal = drop_ok.shift(1).fillna(False) & wick_ok & exhaustion_ok

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop_magnitude"] = drop_magnitude
    out["drop_threshold"] = drop_threshold
    out["lower_wick"] = lower_wick
    out["body"] = body
    out["wick_ratio"] = wick_ratio
    out["close_position"] = close_position
    out["prior_max_vol"] = prior_max_vol
    out["volume"] = volume
    out["rejection_signal"] = rejection_signal.astype(float)

    return out


def generate_signals(df, drop_len, drop_atr, wick_mult, vol_lookback, max_hold):
    ind = indicators(df, drop_len, drop_atr, wick_mult, vol_lookback, max_hold)
    atr = ind["atr"]

    rejection_signal = ind["rejection_signal"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    rej_high = df["high"].values
    rej_low = df["low"].values
    close_vals = df["close"].values
    atr_vals = atr.values
    rejection_vals = rejection_signal.values

    in_position = False
    bars_in_position = 0
    ref_high = np.nan
    ref_low = np.nan
    ref_atr = np.nan

    for i in range(n):
        if in_position:
            bars_in_position += 1
            exit_now = False
            if close_vals[i] > ref_high:
                exit_now = True
            elif not np.isnan(ref_atr) and close_vals[i] < (ref_low - 0.5 * ref_atr):
                exit_now = True
            elif bars_in_position >= max_hold:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
                ref_high = np.nan
                ref_low = np.nan
                ref_atr = np.nan
            continue

        # entrada en la apertura de la barra siguiente a la barra de rechazo ya cerrada
        if i > 0 and rejection_vals[i - 1]:
            entries.iloc[i] = True
            in_position = True
            bars_in_position = 0
            ref_high = rej_high[i - 1]
            ref_low = rej_low[i - 1]
            ref_atr = atr_vals[i - 1]

    return entries, exits