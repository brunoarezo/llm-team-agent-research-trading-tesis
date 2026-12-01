import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_oeste": (0.0010, 0.0100, "float"),
    "k_objetivo": (0.30, 1.50, "float"),
    "hold_max": (1, 8, "int"),
}


def _broker_frame(df):
    """Construye las columnas de apoyo (hora/día del bróker NY+7, bloques W/X)
    usando únicamente información contemporánea o pasada respecto de cada fila."""
    ts_broker = df.index + pd.Timedelta(hours=7)
    hour_broker = pd.Series(ts_broker.hour, index=df.index)
    date_broker = pd.Series(ts_broker.normalize(), index=df.index)

    valid_bar = (df["high"] > df["low"]) & (df["volume"] > 0)

    tmp = pd.DataFrame(
        {
            "day": date_broker.values,
            "hour": hour_broker.values,
            "close": df["close"].values,
            "valid": valid_bar.values,
        },
        index=df.index,
    )

    map8 = (
        tmp[tmp["hour"] == 8]
        .drop_duplicates(subset="day", keep="first")
        .set_index("day")[["close", "valid"]]
    )
    map20 = (
        tmp[tmp["hour"] == 20]
        .drop_duplicates(subset="day", keep="first")
        .set_index("day")[["close", "valid"]]
    )

    day_prev = date_broker - pd.Timedelta(days=1)

    W = pd.Series(np.nan, index=df.index)
    validW = pd.Series(False, index=df.index)
    X = pd.Series(np.nan, index=df.index)
    validX = pd.Series(False, index=df.index)

    mask8 = hour_broker == 8
    idx8 = df.index[mask8]
    if len(idx8) > 0:
        dp8 = day_prev.loc[idx8]

        w_vals = map8["close"].reindex(dp8)
        W.loc[idx8] = w_vals.values
        wv = map8["valid"].reindex(dp8).fillna(False).astype(bool)
        validW.loc[idx8] = wv.values

        x_vals = map20["close"].reindex(dp8)
        X.loc[idx8] = x_vals.values
        xv = map20["valid"].reindex(dp8).fillna(False).astype(bool)
        validX.loc[idx8] = xv.values

    return hour_broker, valid_bar, W, validW, X, validX


def indicators(df, umbral_oeste, k_objetivo, hold_max):
    hour_broker, valid_bar, W, validW, X, validX = _broker_frame(df)

    Y = df["close"]
    validY = valid_bar

    with np.errstate(divide="ignore", invalid="ignore"):
        r_oeste = np.log(X / W)
        r_no_comex = np.log(Y / X)
        objetivo_level = Y * np.exp(k_objetivo * (np.log(W) - np.log(Y)))

    out = pd.DataFrame(index=df.index)
    out["hour_broker"] = hour_broker
    out["w_level"] = W
    out["x_level"] = X
    out["r_oeste"] = r_oeste
    out["r_no_comex"] = r_no_comex
    out["objetivo_level"] = objetivo_level
    out["valid_bar"] = valid_bar.astype(float)
    out["validW"] = validW.astype(float)
    out["validX"] = validX.astype(float)
    out["validY"] = validY.astype(float)
    return out


def generate_signals(df, umbral_oeste, k_objetivo, hold_max):
    hour_broker, valid_bar, W, validW, X, validX = _broker_frame(df)

    Y = df["close"]
    validY = valid_bar

    with np.errstate(divide="ignore", invalid="ignore"):
        r_oeste = np.log(X / W)
        r_no_comex = np.log(Y / X)

    mask8 = hour_broker == 8

    cond = (
        mask8
        & validW
        & validX
        & validY
        & W.notna()
        & X.notna()
        & (r_oeste <= -umbral_oeste)
        & (r_no_comex >= 0.0)
    )
    entries_mask = cond.fillna(False).astype(bool).values

    close = df["close"].values
    W_arr = W.values
    n = len(df)

    hour_arr = hour_broker.values
    eligible_exit = np.isin(hour_arr, [12, 16, 20])
    eligible_positions = np.flatnonzero(eligible_exit)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    hold_max_int = int(hold_max)
    in_trade_until = -1

    for p in range(n):
        if not entries_mask[p]:
            continue
        if p <= in_trade_until:
            continue

        E = close[p]
        Wp = W_arr[p]
        if not (Wp > 0) or not (E > 0):
            continue

        objetivo = E * math.exp(k_objetivo * (math.log(Wp) - math.log(E)))

        start_idx = np.searchsorted(eligible_positions, p, side="right")
        candidates = eligible_positions[start_idx:start_idx + hold_max_int]
        if len(candidates) < hold_max_int:
            # No hay suficientes barras occidentales restantes para definir
            # la salida completa: se descarta esta entrada (no se abre).
            continue

        exit_pos = None
        for c in candidates:
            if close[c] >= objetivo:
                exit_pos = c
                break
        if exit_pos is None:
            exit_pos = candidates[-1]

        entries_out[p] = True
        exits_out[exit_pos] = True
        in_trade_until = exit_pos

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits