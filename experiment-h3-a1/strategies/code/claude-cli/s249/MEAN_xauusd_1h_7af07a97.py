import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_min": (0.5, 3.0, "float"),
    "trend_n": (10, 60, "int"),
    "hold_max": (2, 12, "int"),
    "s": (0.5, 3.0, "float"),
    "atr_period": (7, 21, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, d_min, trend_n, hold_max, s, atr_period):
    idx = df.index
    hour = idx.hour

    atr = _atr(df, atr_period)

    # Última barra antes de la apertura de Londres (hora 07 UTC): la barra de hora 06.
    is_pre_london = hour == 6
    # Barra de referencia del cierre de NY previo: hora 21 UTC (cierre aprox. sesión NY).
    is_ny_close = hour == 21
    # Primera barra de la ventana de Londres: hora 07 UTC.
    is_london_open = hour == 7

    # Propagar hacia adelante (solo con datos pasados) el último close de NY y el último close pre-Londres.
    ny_close_val = df["close"].where(is_ny_close).ffill()
    pre_london_close_val = df["close"].where(is_pre_london).ffill()
    pre_london_atr_val = atr.where(is_pre_london).ffill()

    # Desplazamiento nocturno normalizado por ATR (calculado con datos hasta el cierre de NY,
    # es decir con el ATR tomado en la barra pre-Londres, que ya incorpora el propio hueco).
    d = (pre_london_close_val - ny_close_val) / pre_london_atr_val

    trend_sma = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    # Mínimo nocturno: mínimo del low entre el cierre de NY y la barra pre-Londres.
    # Se aproxima con un rolling min de tamaño acotado (ventana nocturna típica: desde
    # hora 21 hasta hora 06, 10 barras), usando solo datos ya cerrados.
    night_low = df["low"].rolling(10, min_periods=1).min().where(is_pre_london).ffill()

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["ny_close_ref"] = ny_close_val
    out["pre_london_close"] = pre_london_close_val
    out["d_overnight"] = d
    out["trend_sma"] = trend_sma
    out["night_low"] = night_low
    out["is_london_open"] = is_london_open
    return out


def generate_signals(df, d_min, trend_n, hold_max, s, atr_period):
    ind = indicators(df, d_min, trend_n, hold_max, s, atr_period)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    ny_close_ref = ind["ny_close_ref"].values
    d_overnight = ind["d_overnight"].values
    trend_sma = ind["trend_sma"].values
    night_low = ind["night_low"].values
    atr = ind["atr"].values
    is_london_open = ind["is_london_open"].values

    entered_today = set()
    dates = df.index.normalize()

    in_position = False
    entry_i = None
    invalid_level = np.nan
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            hit_target = (not np.isnan(target_level)) and close[i] >= target_level
            hit_invalid = (not np.isnan(invalid_level)) and close[i] < invalid_level
            hit_time = bars_held >= hold_max
            if hit_target or hit_invalid or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_i = None
                invalid_level = np.nan
                target_level = np.nan
            continue

        if not is_london_open[i]:
            continue

        d = d_overnight[i]
        ref = ny_close_ref[i]
        tsma = trend_sma[i]
        nlow = night_low[i]
        a = atr[i]

        if np.isnan(d) or np.isnan(ref) or np.isnan(tsma) or np.isnan(nlow) or np.isnan(a):
            continue

        day_key = dates[i]
        if day_key in entered_today:
            continue

        condition_overreaction = d < -d_min
        condition_not_downtrend = close[i] > tsma

        if condition_overreaction and condition_not_downtrend:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            target_level = ref
            invalid_level = nlow - s * a
            entered_today.add(day_key)

    return entries, exits