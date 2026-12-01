import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_max": (0.2, 0.6, "float"),
    "vol_mult": (1.0, 2.0, "float"),
    "hold_bars": (1, 7, "int"),
}


def indicators(df, pos_max, vol_mult, hold_bars):
    hour = df.index.hour

    rng = df["high"] - df["low"]
    pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    hour_series = pd.Series(hour, index=df.index)
    vol_median_same_hour = (
        df["volume"]
        .groupby(hour_series)
        .transform(lambda s: s.shift(1).rolling(20, min_periods=20).median())
    )
    vol_ratio = df["volume"] / vol_median_same_hour.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["pos"] = pos
    out["vol_ratio"] = vol_ratio
    out["range_ok"] = rng > 0
    return out


def generate_signals(df, pos_max, vol_mult, hold_bars):
    ind = indicators(df, pos_max, vol_mult, hold_bars)
    hour = df.index.hour

    fixing_signal = (
        (hour == 17)
        & ind["range_ok"]
        & (ind["pos"] <= pos_max)
        & (ind["vol_ratio"] >= vol_mult)
    )
    fixing_signal = fixing_signal.fillna(False)

    # La barra de hora 17 esta inmediatamente antes de la barra de hora 18
    # en datos horarios (no existe barra de hora 0), asi que un desplazamiento
    # posicional de 1 lleva la senal de la hora 17 a la apertura de la hora 18.
    entries = fixing_signal.shift(1, fill_value=False) & (hour == 18)

    exit_hour_target = 18 + hold_bars
    exits_candidate = entries.shift(hold_bars, fill_value=False)
    exits = exits_candidate & (hour == exit_hour_target)

    # Si la barra de salida prevista no existe en la sesion (p.ej. corte antes
    # de hora 23), cerrar en la ultima barra disponible de esa sesion.
    session_date = pd.Series(df.index.date, index=df.index)
    last_bar_of_session = ~session_date.duplicated(keep="last")

    entries_with_date = entries.copy()
    open_positions = pd.Series(False, index=df.index)
    entry_dates = session_date[entries_with_date]

    fallback_exits = pd.Series(False, index=df.index)
    for d in entry_dates.unique():
        day_mask = session_date == d
        day_entries = entries_with_date & day_mask
        if not day_entries.any():
            continue
        day_exits = exits & day_mask
        if not day_exits.any():
            last_idx = df.index[day_mask][-1]
            if hour[df.index.get_loc(last_idx)] < 23:
                fallback_exits.loc[last_idx] = True

    exits = exits | fallback_exits

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits