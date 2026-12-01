import pandas as pd
import numpy as np

PARAM_SPACE = {
    "margen_atr": (0.02, 0.30, "float"),
    "rechazo_min": (0.15, 0.75, "float"),
    "atr_len": (5, 40, "int"),
}


def _session_basics(df, atr_len):
    hour = df.index.hour
    date = pd.Series(df.index.date, index=df.index)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    contado_mask = hour.isin([16, 18, 20])
    high_c = df["high"].where(contado_mask)
    low_c = df["low"].where(contado_mask)

    tmp = pd.DataFrame(
        {"date": date.values, "high_c": high_c.values, "low_c": low_c.values,
         "close": df["close"].values, "hour": hour},
        index=df.index,
    )

    daily = tmp.groupby("date").agg(L=("high_c", "max"), F=("low_c", "min"))
    c20 = tmp[tmp["hour"] == 20].groupby("date")["close"].first()
    daily = daily.join(c20.rename("C"))

    valid = daily["L"] > daily["F"]
    rechazo = pd.Series(np.where(valid, (daily["L"] - daily["C"]) / (daily["L"] - daily["F"]), np.nan),
                         index=daily.index)
    daily["rechazo"] = rechazo
    daily["valid"] = valid & (daily["L"] > daily["C"])

    shifted = daily.shift(1)

    L_prev = date.map(shifted["L"])
    F_prev = date.map(shifted["F"])
    C_prev = date.map(shifted["C"])
    rechazo_prev = date.map(shifted["rechazo"])
    valid_prev = date.map(shifted["valid"]).fillna(False).astype(bool)

    return hour, date, atr, L_prev, F_prev, C_prev, rechazo_prev, valid_prev


def indicators(df, margen_atr, rechazo_min, atr_len):
    hour, date, atr, L_prev, F_prev, C_prev, rechazo_prev, valid_prev = _session_basics(df, atr_len)

    breakout_level = L_prev + margen_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["nivel_L_prev"] = L_prev
    out["nivel_F_prev"] = F_prev
    out["cierre_C_prev"] = C_prev
    out["rechazo_prev"] = rechazo_prev
    out["valid_prev"] = valid_prev.astype(float)
    out["breakout_level"] = breakout_level
    out["hour"] = hour
    return out


def generate_signals(df, margen_atr, rechazo_min, atr_len):
    hour, date, atr, L_prev, F_prev, C_prev, rechazo_prev, valid_prev = _session_basics(df, atr_len)

    breakout_level = L_prev + margen_atr * atr

    cond_base = (
        valid_prev
        & (rechazo_prev >= rechazo_min)
        & L_prev.notna()
        & F_prev.notna()
        & atr.notna()
        & (df["open"] <= L_prev)
        & (df["close"] > breakout_level)
    )

    signal_mask = hour.isin([16, 18]) & cond_base

    sig_df = pd.DataFrame({"sig": signal_mask.values, "date": date.values}, index=df.index)
    order = sig_df.groupby("date")["sig"].cumsum()
    first_signal = signal_mask & (order == 1)

    signal16 = first_signal & (hour == 16)
    signal18 = first_signal & (hour == 18)

    stop_trigger_18 = (hour == 18) & df["close"].lt(L_prev) & L_prev.notna()

    grp = pd.Series(date.values, index=df.index)
    has16 = signal16.groupby(grp).transform("any")
    has18 = signal18.groupby(grp).transform("any")
    has_stop18 = stop_trigger_18.groupby(grp).transform("any")

    entries = first_signal.shift(1, fill_value=False)

    exits_20 = (hour == 20) & has16 & has_stop18
    exits_22 = (hour == 22) & ((has16 & ~has_stop18) | has18)
    exits = exits_20 | exits_22

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits