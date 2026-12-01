import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (16, 20, "int"),
    "min_ret": (0.0, 0.5, "float"),
    "ma_len": (5, 60, "int"),
    "exit_hour": (18, 22, "int"),
}


def indicators(df, entry_hour, min_ret, ma_len, exit_hour):
    idx = df.index
    is_friday = idx.dayofweek == 4
    hour = idx.hour
    minute = idx.minute

    session_date = idx.normalize()

    # Retorno intradia desde la apertura de sesion (primera barra de cada dia)
    open_of_day = df.groupby(session_date)["open"].transform("first")
    intraday_ret = (df["close"] / open_of_day - 1.0) * 100.0

    ma = df["close"].rolling(ma_len, min_periods=ma_len).mean()
    price_vs_ma = df["close"] - ma

    out = pd.DataFrame(index=idx)
    out["is_friday"] = is_friday
    out["hour"] = hour
    out["minute"] = minute
    out["intraday_ret_pct"] = intraday_ret
    out["ma"] = ma
    out["price_vs_ma"] = price_vs_ma
    out["is_entry_bar"] = is_friday & (hour == entry_hour) & (minute == 30)
    out["is_exit_bar"] = is_friday & (hour == exit_hour) & (minute == 0)
    return out


def generate_signals(df, entry_hour, min_ret, ma_len, exit_hour):
    ind = indicators(df, entry_hour, min_ret, ma_len, exit_hour)

    entries = (
        ind["is_entry_bar"]
        & (ind["intraday_ret_pct"] > min_ret)
        & (ind["price_vs_ma"] > 0)
        & ind["ma"].notna()
    )

    exits = ind["is_exit_bar"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits