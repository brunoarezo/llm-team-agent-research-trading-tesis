import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (10, 22, "int"),
    "umbral_debilidad": (0.1, 3.0, "float"),
    "n_vol": (5, 30, "int"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, hora_cierre, umbral_debilidad, n_vol, hold_bars):
    close = df["close"]
    open_ = df["open"]

    dow = df.index.dayofweek
    hour = df.index.hour
    day_key = df.index.normalize()

    is_friday = pd.Series(dow == 4, index=df.index)

    first_open_of_day = open_.groupby(day_key).transform("first")
    ret_viernes = close / first_open_of_day - 1.0

    target_hour = int(hora_cierre) - (int(hora_cierre) % 2)
    is_target_bar = pd.Series(hour == target_hour, index=df.index)

    bar_ret = close.pct_change()
    vol = bar_ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_prev = vol.shift(1)

    umbral_negativo = -umbral_debilidad * vol_prev

    out = pd.DataFrame(index=df.index)
    out["ret_viernes"] = ret_viernes
    out["vol_prev"] = vol_prev
    out["umbral_negativo"] = umbral_negativo
    out["is_friday_target_bar"] = (is_friday & is_target_bar).astype(float)
    return out


def generate_signals(df, hora_cierre, umbral_debilidad, n_vol, hold_bars):
    ind = indicators(df, hora_cierre, umbral_debilidad, n_vol, hold_bars)

    candidate = ind["is_friday_target_bar"] > 0
    debil = (ind["ret_viernes"] < 0) & (ind["ret_viernes"] < ind["umbral_negativo"])

    entries = (candidate & debil).fillna(False)
    exits = entries.shift(int(hold_bars), fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits