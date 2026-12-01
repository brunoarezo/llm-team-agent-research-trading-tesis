import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 14, "int"),
    "umbral_debil": (0.005, 0.04, "float"),
    "vol_max": (1.0, 4.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (2, 24, "int"),
}


def _weekend_close_returns(df):
    dow = df.index.dayofweek  # Monday=0 ... Sunday=6

    # Marca el cierre de la última barra del viernes (dow==4) y del domingo (dow==6)
    is_fri = dow == 4
    is_sun = dow == 6

    last_fri_close = pd.Series(np.where(is_fri, df["close"], np.nan), index=df.index)
    last_fri_close = last_fri_close.ffill()

    last_sun_close = pd.Series(np.where(is_sun, df["close"], np.nan), index=df.index)
    last_sun_close = last_sun_close.ffill()

    weekend_ret = (last_sun_close - last_fri_close) / last_fri_close
    return last_fri_close, last_sun_close, weekend_ret


def _weekend_avg_range(df):
    dow = df.index.dayofweek
    is_weekend = (dow == 5) | (dow == 6)  # sabado y domingo
    rng = df["high"] - df["low"]
    weekend_rng = pd.Series(np.where(is_weekend, rng, np.nan), index=df.index)
    # promedio acumulado del fin de semana en curso (se resetea cada semana),
    # usando solo datos ya vistos (sin mirar al futuro)
    week_id = df.index.isocalendar().week.astype(int) + df.index.isocalendar().year.astype(int) * 100
    grp = weekend_rng.groupby(week_id)
    cum_sum = grp.cumsum()
    cum_count = weekend_rng.notna().groupby(week_id).cumsum()
    avg_weekend_rng = cum_sum / cum_count
    avg_weekend_rng = avg_weekend_rng.ffill()
    return avg_weekend_rng


def indicators(df, hora_entrada, umbral_debil, vol_max, n_atr, hold_bars):
    last_fri_close, last_sun_close, weekend_ret = _weekend_close_returns(df)
    avg_weekend_rng = _weekend_avg_range(df)

    prev = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev).abs(),
        (df["low"] - prev).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=1).mean()

    out = pd.DataFrame(index=df.index)
    out["last_fri_close"] = last_fri_close
    out["last_sun_close"] = last_sun_close
    out["weekend_ret"] = weekend_ret
    out["avg_weekend_range"] = avg_weekend_rng
    out["atr"] = atr
    out["weekend_range_ratio"] = avg_weekend_rng / atr
    return out


def generate_signals(df, hora_entrada, umbral_debil, vol_max, n_atr, hold_bars):
    ind = indicators(df, hora_entrada, umbral_debil, vol_max, n_atr, hold_bars)

    dow = df.index.dayofweek
    hour = df.index.hour

    is_monday = dow == 0

    # primera barra del lunes cuya hora >= hora_entrada
    monday_entry_hour = pd.Series(np.where(is_monday & (hour >= hora_entrada), 1, 0), index=df.index)
    is_first_monday_slot = (monday_entry_hour == 1) & (monday_entry_hour.groupby(
        df.index.isocalendar().week.astype(int) + df.index.isocalendar().year.astype(int) * 100
    ).cumsum() == 1)

    weekend_debil = ind["weekend_ret"] < -umbral_debil
    vol_ok = ind["weekend_range_ratio"] <= vol_max

    entries = is_first_monday_slot & weekend_debil & vol_ok
    entries = entries.fillna(False)

    # salida: hold_bars barras despues de la entrada, o cierre supera el cierre del viernes previo
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    close = df["close"].to_numpy()
    fri_close = ind["last_fri_close"].to_numpy()

    for i in entry_idx:
        target = min(i + hold_bars, n - 1)
        exit_pos = target
        for j in range(i + 1, target + 1):
            if not np.isnan(fri_close[j]) and close[j] > fri_close[j]:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits