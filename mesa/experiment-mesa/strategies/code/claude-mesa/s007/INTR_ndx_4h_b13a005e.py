import numpy as np
import pandas as pd

PARAM_SPACE = {
    "loc_c": (0.30, 0.95, "float"),
    "n_ref": (5, 30, "int"),
    "stop_atr": (3.0, 10.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, loc_c, n_ref, stop_atr):
    hour = df.index.hour
    is_block12 = hour == 12

    # (1) posicion del cierre dentro del bloque, para todas las barras
    rng = df["high"] - df["low"]
    loc = (df["close"] - df["low"]) / rng
    loc = loc.where(rng > 0)

    # (2) participacion: volumen del bloque de las 12:00 vs mediana de sus
    # ultimas n_ref apariciones (estrictamente anteriores, sin la actual)
    vol12 = df["volume"].where(is_block12)
    vol12_only = vol12.dropna()
    median_prev = vol12_only.shift(1).rolling(n_ref, min_periods=n_ref).median()
    part12 = vol12_only / median_prev
    part = part12.reindex(df.index)

    # ATR(14) sobre barras de 4h, usando solo datos hasta la barra actual
    tr = _true_range(df)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "loc": loc,
            "part": part,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, loc_c, n_ref, stop_atr):
    ind = indicators(df, loc_c, n_ref, stop_atr)

    n = len(df)
    idx = df.index
    hour = idx.hour
    dates = idx.normalize()

    loc = ind["loc"].values
    part = ind["part"].values
    atr = ind["atr"].values

    lo_band = loc_c - 0.15
    hi_band = loc_c + 0.15

    is_block12 = hour == 12
    loc_cond = (~np.isnan(loc)) & (loc >= lo_band) & (loc <= hi_band)
    part_cond = (~np.isnan(part)) & (part <= 1.15)
    signal_12 = is_block12 & loc_cond & part_cond

    # dias de calendario presentes en la serie (dias habiles del broker)
    trading_days = np.array(sorted(pd.unique(dates)))
    date_to_pos = {d: i for i, d in enumerate(trading_days)}

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    opens = df["open"].values
    lows = df["low"].values

    in_position = False
    stop_level = np.nan
    exit_target_date = None

    for i in range(n):
        h = hour[i]

        if in_position:
            exited = False
            if h != 0:  # la barra de 00:00 nunca se evalua para el stop
                if lows[i] <= stop_level:
                    exits[i] = True
                    exited = True
                elif h == 20 and exit_target_date is not None and dates[i] >= exit_target_date:
                    exits[i] = True
                    exited = True
            if exited:
                in_position = False
                stop_level = np.nan
                exit_target_date = None
            continue

        # sin posicion abierta: evaluar posible entrada en el open del
        # bloque de las 16:00, condicionada a la senal del bloque 12:00
        # del MISMO dia inmediatamente anterior en la serie
        if h == 16 and i > 0 and hour[i - 1] == 12 and dates[i - 1] == dates[i] and signal_12[i - 1]:
            atr_val = atr[i - 1]
            if not np.isnan(atr_val):
                entries[i] = True
                in_position = True
                entry_price = opens[i]
                stop_level = entry_price - stop_atr * atr_val

                entry_date = dates[i]
                pos = date_to_pos.get(entry_date)
                if pos is not None:
                    target_pos = pos + 2
                    if target_pos >= len(trading_days):
                        target_pos = len(trading_days) - 1
                    exit_target_date = trading_days[target_pos]
                else:
                    exit_target_date = entry_date

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits