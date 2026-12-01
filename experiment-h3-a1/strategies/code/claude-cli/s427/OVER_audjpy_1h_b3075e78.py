import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 6, "int"),
    "friday_return_max": (-0.02, 0.01, "float"),
    "hold_bars": (2, 40, "int"),
    "vol_cap": (1.0, 4.5, "float"),
}


def indicators(df, entry_hour, friday_return_max, hold_bars, vol_cap):
    close = df["close"]
    open_ = df["open"]

    # Volatilidad realizada (solo pasado): std de retornos en las últimas 50 barras,
    # comparada con la mediana de esa misma serie en las últimas 250 barras.
    returns = close.pct_change()
    vol_now = returns.rolling(50, min_periods=50).std()
    vol_median = vol_now.rolling(250, min_periods=50).median()
    vol_ratio = vol_now / vol_median

    # Retorno diario completo (apertura->cierre del día) por fecha calendario.
    dates = pd.Series(df.index.normalize(), index=df.index)
    day_open = df.groupby(dates)["open"].first()
    day_close = df.groupby(dates)["close"].last()
    day_return = day_close / day_open - 1.0

    # Desplazamos una posición DENTRO del índice de días de trading: el valor que
    # queda disponible al iniciar el día D es el retorno ya cerrado del día de
    # trading anterior (viernes, cuando D es lunes). No usa nada del propio día D
    # ni del día anterior antes de que éste terminara.
    prev_trading_day_return = day_return.shift(1)

    last_completed_day_return = dates.map(prev_trading_day_return)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["vol_now"] = vol_now
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["last_friday_return"] = last_completed_day_return
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, entry_hour, friday_return_max, hold_bars, vol_cap):
    ind = indicators(
        df,
        entry_hour=entry_hour,
        friday_return_max=friday_return_max,
        hold_bars=hold_bars,
        vol_cap=vol_cap,
    )

    is_monday = ind["dow"] == 0
    is_entry_hour = ind["hour"] == entry_hour

    friday_ok = ind["last_friday_return"] < friday_return_max
    vol_ok = ind["vol_now"] <= (vol_cap * ind["vol_median"])

    valid = ind["vol_now"].notna() & ind["vol_median"].notna() & ind["last_friday_return"].notna()

    entries = is_monday & is_entry_hour & friday_ok & vol_ok & valid
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits