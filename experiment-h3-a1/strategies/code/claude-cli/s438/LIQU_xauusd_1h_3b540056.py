import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_mult": (0.25, 2.0, "float"),
    "atr_len": (10, 60, "int"),
    "take_profit_mult": (0.25, 2.0, "float"),
    "max_hold_bars": (3, 16, "int"),
}


def _asia_session_min(df):
    # Sesión asiática aproximada: 00:00-08:00 UTC (horario de referencia de
    # apertura de Tokio/Shanghai hasta cierre antes de Londres).
    hours = df.index.hour
    is_asia = (hours >= 0) & (hours < 8)

    asia_low = pd.Series(np.nan, index=df.index)
    day = df.index.normalize()

    # mínimo acumulado del tramo asiático del día en curso (solo barras ya
    # cerradas), expuesto por barra
    tmp = pd.DataFrame({"day": day, "is_asia": is_asia, "low": df["low"]})
    grp_min = tmp["low"].where(tmp["is_asia"]).groupby(tmp["day"]).cummin()
    asia_low = grp_min

    # El nivel del día solo queda "fijado" una vez cerrado el tramo asiático:
    # por día, tomamos el último valor cummin observado dentro del tramo
    # asiático y lo propagamos (ffill) hacia el resto del día, sin usar
    # datos del futuro (dentro del propio tramo asiático se va construyendo
    # con cummin, fuera de él se mantiene fijo con ffill desde el último
    # valor conocido).
    fixed = asia_low.where(tmp["is_asia"])
    fixed_by_day = fixed.groupby(tmp["day"]).ffill()

    return fixed_by_day


def indicators(df, break_mult, atr_len, take_profit_mult, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=int(atr_len), min_periods=int(atr_len)).mean()

    asia_min = _asia_session_min(df)

    # distancia (en unidades de ATR) entre el cierre y el mínimo asiático:
    # negativo cuando el cierre está por debajo del mínimo asiático
    dist_atr = (close - asia_min) / atr

    vol = df["volume"]
    vol_median_50 = vol.rolling(window=50, min_periods=50).median()
    vol_ratio = vol / vol_median_50

    out = pd.DataFrame({
        "atr": atr,
        "asia_min": asia_min,
        "dist_atr": dist_atr,
        "vol_ratio": vol_ratio,
    }, index=df.index)

    return out


def generate_signals(df, break_mult, atr_len, take_profit_mult, max_hold_bars):
    ind = indicators(df, break_mult, atr_len, take_profit_mult, max_hold_bars)

    close = df["close"]
    atr = ind["atr"]
    asia_min = ind["asia_min"]
    dist_atr = ind["dist_atr"]
    vol_ratio = ind["vol_ratio"]

    valid = atr.notna() & asia_min.notna() & vol_ratio.notna()

    break_cond = dist_atr < -float(break_mult)
    volume_cond = vol_ratio > 1.0
    entry_signal = valid & break_cond & volume_cond

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_asia_min = np.nan
    entry_atr = np.nan

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    asia_min_vals = asia_min.to_numpy()
    entry_signal_vals = entry_signal.to_numpy()

    max_hold = int(max_hold_bars)
    bm = float(break_mult)
    tpm = float(take_profit_mult)

    for i in range(n):
        if in_position:
            take_profit_level = entry_asia_min + tpm * entry_atr
            tail_cut_level = entry_price - bm * entry_atr
            bars_held = i - entry_idx

            hit_tp = close_vals[i] >= take_profit_level
            hit_tail_cut = close_vals[i] <= tail_cut_level
            hit_time = bars_held >= max_hold

            if hit_tp or hit_tail_cut or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_asia_min = np.nan
                entry_atr = np.nan
        else:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_asia_min = asia_min_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits