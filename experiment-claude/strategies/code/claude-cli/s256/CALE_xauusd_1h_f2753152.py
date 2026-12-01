import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "r_barras": (2, 12, "int"),
    "v_barras": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
    "atr_stop_mult": (0.5, 3.0, "float"),
}


def indicators(df, hora_entrada, r_barras, v_barras, hold_bars, atr_stop_mult):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]

    hour = df.index.hour
    dow = df.index.dayofweek  # 0=lunes, 1=martes

    ret_r = close.pct_change(r_barras)

    vol_r = volume.rolling(r_barras).sum()

    same_hour_mask = pd.Series(hour == hora_entrada, index=df.index)
    vol_r_same_hour = vol_r.where(same_hour_mask)
    vol_r_same_hour_filled = vol_r_same_hour.ffill()
    vol_median_same_hour = vol_r_same_hour_filled.rolling(v_barras, min_periods=1).median()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_r"] = ret_r
    out["vol_r"] = vol_r
    out["vol_median_same_hour"] = vol_median_same_hour
    out["atr20"] = atr20
    out["hour"] = hour
    out["dow"] = dow
    return out


def generate_signals(df, hora_entrada, r_barras, v_barras, hold_bars, atr_stop_mult):
    ind = indicators(df, hora_entrada, r_barras, v_barras, hold_bars, atr_stop_mult)

    close = df["close"]
    low = df["low"]

    dias_permitidos = [0, 1]  # lunes, martes
    is_dia = ind["dow"].isin(dias_permitidos)
    is_hora = ind["hour"] == hora_entrada

    flujo_venta = ind["ret_r"] < 0
    volumen_alto = ind["vol_r"] > ind["vol_median_same_hour"]

    entries = (is_dia & is_hora & flujo_venta & volumen_alto).fillna(False)

    entries = entries & ind["ret_r"].notna() & ind["vol_median_same_hour"].notna()

    n = len(df)
    exit_time = pd.Series(False, index=df.index)
    entry_price = pd.Series(np.nan, index=df.index)
    atr_at_entry = pd.Series(np.nan, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_flags = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    atr_vals = ind["atr20"].to_numpy()
    low_vals = low.to_numpy()

    stop_hit_flags = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        ep = close_vals[pos]
        atr = atr_vals[pos]
        stop_level = ep - atr_stop_mult * atr if not np.isnan(atr) else -np.inf

        stop_exit_pos = None
        if not np.isnan(stop_level):
            end_search = min(exit_pos, n - 1) if exit_pos < n else n - 1
            for j in range(pos + 1, end_search + 1):
                if low_vals[j] <= stop_level:
                    stop_exit_pos = j
                    break

        if stop_exit_pos is not None:
            exit_flags[stop_exit_pos] = True
        elif exit_pos < n:
            exit_flags[exit_pos] = True
        else:
            exit_flags[n - 1] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits