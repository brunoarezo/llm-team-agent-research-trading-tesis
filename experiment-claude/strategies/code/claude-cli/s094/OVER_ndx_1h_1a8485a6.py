import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 17, "int"),
    "umbral_pos": (0.4, 0.85, "float"),
    "vol_n": (6, 30, "int"),
    "vol_max": (1.2, 3.0, "float"),
    "hold_max": (12, 40, "int"),
}


def _daily_range_pos(df, hora_cierre):
    """Para cada barra, posición del close respecto al rango high-low del
    día completo ya cerrado (día de calendario anterior al de la barra
    actual), calculada sin usar información futura."""
    day = df.index.normalize()
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()

    # el rango de "ayer" (día calendario anterior al de la barra actual)
    prev_high = daily_high.shift(1)
    prev_low = daily_low.shift(1)

    prev_high_al = prev_high.reindex(day).to_numpy()
    prev_low_al = prev_low.reindex(day).to_numpy()

    rng = prev_high_al - prev_low_al
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = (df["close"].to_numpy() - prev_low_al) / rng

    pos = pd.Series(pos, index=df.index)
    pos[~np.isfinite(pos)] = np.nan
    return pos, pd.Series(prev_high_al, index=df.index), pd.Series(prev_low_al, index=df.index)


def indicators(df, hora_cierre, umbral_pos, vol_n, vol_max, hold_max):
    close = df["close"]

    # posición del cierre de cada barra dentro del rango del día previo cerrado
    pos, prev_high, prev_low = _daily_range_pos(df, hora_cierre)

    # marca de la última barra de la sesión de contado (hora == hora_cierre)
    is_close_bar = (df.index.hour == hora_cierre).astype(int)

    # volatilidad realizada de las ultimas vol_n barras (retornos log)
    ret = np.log(close / close.shift(1))
    realized_vol = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_median_250 = realized_vol.rolling(250, min_periods=vol_n).median()
    vol_ratio = realized_vol / vol_median_250

    out = pd.DataFrame(index=df.index)
    out["daily_range_pos"] = pos
    out["prev_day_high"] = prev_high
    out["prev_day_low"] = prev_low
    out["is_close_bar"] = is_close_bar
    out["realized_vol"] = realized_vol
    out["vol_median_250"] = vol_median_250
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, hora_cierre, umbral_pos, vol_n, vol_max, hold_max):
    ind = indicators(df, hora_cierre, umbral_pos, vol_n, vol_max, hold_max)
    idx = df.index
    n = len(idx)

    is_close_bar = ind["is_close_bar"].to_numpy().astype(bool)
    pos_ok = (ind["daily_range_pos"].to_numpy() >= umbral_pos)
    vol_ok = (ind["vol_ratio"].to_numpy() <= vol_max)

    valid = ~np.isnan(ind["daily_range_pos"].to_numpy()) & ~np.isnan(ind["vol_ratio"].to_numpy())

    entry_condition = is_close_bar & pos_ok & vol_ok & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hours = idx.hour
    days = idx.normalize()

    i = 0
    while i < n:
        if entry_condition[i]:
            entries[i] = True
            entry_day = days[i]
            # buscar la primera barra tras hora_cierre + gap: primera barra
            # de un día de calendario posterior con hour == hora_cierre + 1
            # (primera barra de reapertura del contado tras el cierre)
            reopen_hour = (hora_cierre + 1) % 24
            j = i + 1
            found = -1
            limit = min(n, i + 1 + hold_max)
            while j < limit:
                if days[j] > entry_day and hours[j] == reopen_hour:
                    found = j
                    break
                j += 1
            if found != -1:
                exits[found] = True
                i = found + 1
                continue
            else:
                # salida forzada: no se encontró reapertura dentro de hold_max
                forced = min(i + hold_max, n - 1)
                exits[forced] = True
                i = forced + 1
                continue
        i += 1

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits