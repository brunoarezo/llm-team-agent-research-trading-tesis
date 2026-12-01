import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (12, 23, "int"),
    "prev_bars": (12, 72, "int"),
    "vol_cap": (0.6, 1.4, "float"),
    "hold_bars": (6, 48, "int"),
    "take_pct": (0.5, 5.0, "float"),
}


def indicators(df, entry_hour, prev_bars, vol_cap, hold_bars, take_pct):
    out = pd.DataFrame(index=df.index)

    hour = df.index.hour
    dow = df.index.dayofweek  # Monday=0 ... Sunday=6

    out["hour"] = hour
    out["dow"] = dow

    # true range para medir "libro delgado sin pánico"
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["true_range"] = tr

    atr_24 = tr.rolling(24, min_periods=24).mean()
    atr_168 = tr.rolling(24 * 7, min_periods=24 * 7).mean()
    out["atr_24"] = atr_24
    out["atr_168"] = atr_168
    out["vol_ratio"] = atr_24 / atr_168

    # retorno de las ultimas prev_bars barras cerradas (excluyendo la actual)
    close_prev = df["close"].shift(1)
    ret_prev = close_prev / close_prev.shift(prev_bars) - 1.0
    out["ret_prev_bars"] = ret_prev

    # retorno acumulado desde el cierre del viernes hasta la barra actual (fin de semana)
    is_friday = dow == 4
    friday_close = df["close"].where(is_friday)
    friday_close_ffill = friday_close.ffill()
    ret_weekend = df["close"] / friday_close_ffill - 1.0
    out["ret_weekend"] = ret_weekend

    out["vol_cap_level"] = vol_cap
    out["take_pct_level"] = take_pct
    out["hold_bars_level"] = float(hold_bars)

    return out


def generate_signals(df, entry_hour, prev_bars, vol_cap, hold_bars, take_pct):
    ind = indicators(df, entry_hour, prev_bars, vol_cap, hold_bars, take_pct)

    hour = ind["hour"]
    dow = ind["dow"]

    is_entry_hour = hour == entry_hour

    # Ventana 1: domingo (dow == 6), reapertura institucional inminente,
    # condicionada a que el retorno de fin de semana sea negativo o nulo.
    sunday_cond = (dow == 6) & is_entry_hour & (ind["ret_weekend"] <= 0)

    # Ventana 2: cualquier dia, reapertura asiatica diaria con libro delgado
    # sin expansion de volatilidad.
    daily_cond = (
        is_entry_hour
        & (ind["ret_prev_bars"] < 0)
        & (ind["vol_ratio"] < vol_cap)
    )

    entries = (sunday_cond | daily_cond).fillna(False)

    # Salida: hold_bars barras despues de la entrada, o take profit alcanzado.
    entry_price = df["close"].where(entries).ffill()
    bars_since_entry = np.arange(len(df), dtype=float)
    last_entry_idx = pd.Series(
        np.where(entries.values, bars_since_entry, np.nan), index=df.index
    ).ffill()
    bars_held = bars_since_entry - last_entry_idx.values

    cum_ret_since_entry = df["close"].values / entry_price.values - 1.0

    has_active_entry = ~np.isnan(last_entry_idx.values)
    time_exit = has_active_entry & (bars_held >= hold_bars)
    take_exit = has_active_entry & (cum_ret_since_entry >= take_pct / 100.0)

    exits = pd.Series(time_exit | take_exit, index=df.index).fillna(False)
    exits = exits & ~entries

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits