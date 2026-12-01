import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_entrada": (1, 8, "int"),      # nº de barras de 30min antes del fixing de las 9:55 JST
    "M": (5, 60, "int"),             # periodo de la media móvil filtro de tendencia
    "mult_atr": (0.5, 4.0, "float"), # múltiplo de ATR para el stop de seguridad
}

TOKYO_TZ = "Asia/Tokyo"
FIXING_HOUR = 9
FIXING_MIN = 30      # la barra 30min que empieza a las 9:30 JST contiene el fixing de las 9:55
ATR_PERIOD = 14       # periodo fijo del ATR de 30min usado para el stop


def _tokyo_index(df):
    idx = df.index
    # Se asume timestamp de la barra en UTC (convención habitual en feeds de forex).
    # Japón no aplica horario de verano, por lo que Asia/Tokyo es siempre UTC+9.
    if idx.tz is None:
        idx_utc = idx.tz_localize("UTC")
    else:
        idx_utc = idx.tz_convert("UTC")
    return idx_utc.tz_convert(TOKYO_TZ)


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


def indicators(df, h_entrada, M, mult_atr):
    tokyo_idx = _tokyo_index(df)
    minute_of_day = pd.Series(tokyo_idx.hour * 60 + tokyo_idx.minute, index=df.index)

    fixing_minute = FIXING_HOUR * 60 + FIXING_MIN
    entry_minute = fixing_minute - 30 * h_entrada

    is_business_day = pd.Series(tokyo_idx.dayofweek < 5, index=df.index)
    is_fixing_bar = (minute_of_day == fixing_minute) & is_business_day
    is_entry_bar = (minute_of_day == entry_minute) & is_business_day

    ma = df["close"].rolling(M, min_periods=M).mean()
    atr = _atr(df, ATR_PERIOD)
    stop_level = df["close"] - mult_atr * atr

    out = pd.DataFrame(index=df.index)
    out["minute_of_day"] = minute_of_day
    out["is_business_day"] = is_business_day
    out["is_entry_bar"] = is_entry_bar
    out["is_fixing_bar"] = is_fixing_bar
    out["ma"] = ma
    out["atr"] = atr
    out["stop_level"] = stop_level
    return out


def generate_signals(df, h_entrada, M, mult_atr):
    ind = indicators(df, h_entrada, M, mult_atr)

    entry_candidate = (
        ind["is_entry_bar"]
        & (df["close"] > ind["ma"])
        & ind["stop_level"].notna()
    )

    n = len(df)
    low = df["low"].to_numpy()
    stop_level_arr = ind["stop_level"].to_numpy()
    entry_cand_arr = entry_candidate.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    current_stop = np.nan
    bars_left = 0

    for i in range(n):
        if in_position:
            bars_left -= 1
            if low[i] <= current_stop or bars_left <= 0:
                exits_arr[i] = True
                in_position = False
                current_stop = np.nan
                continue

        if (not in_position) and entry_cand_arr[i]:
            entries_arr[i] = True
            in_position = True
            current_stop = stop_level_arr[i]
            bars_left = h_entrada

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits