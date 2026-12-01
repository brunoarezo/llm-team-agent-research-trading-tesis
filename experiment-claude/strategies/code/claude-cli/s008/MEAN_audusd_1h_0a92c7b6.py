import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_start_hour": (0, 4, "int"),
    "asia_end_hour": (5, 9, "int"),
    "atr_period": (7, 21, "int"),
    "k_break": (0.1, 1.5, "float"),
    "max_bars": (4, 24, "int"),
}


def _asian_range(df, asia_start_hour, asia_end_hour):
    """Calcula min/max/mid del rango asiático del día en curso, usando
    SOLO barras cerradas dentro de la ventana [asia_start_hour, asia_end_hour)
    y anteriores a la barra actual. Se propaga hacia adelante dentro del
    mismo día natural (UTC) tras terminar la ventana."""
    idx = df.index
    hours = idx.hour
    day = idx.normalize()

    in_window = (hours >= asia_start_hour) & (hours < asia_end_hour)

    # high/low de la barra solo si pertenece a la ventana asiática, si no NaN
    win_high = df["high"].where(in_window)
    win_low = df["low"].where(in_window)

    win_high_df = pd.DataFrame({"day": day, "h": win_high})
    win_low_df = pd.DataFrame({"day": day, "l": win_low})

    # máximo/mínimo acumulado dentro de cada día natural, solo con barras
    # ya cerradas (cummax/cummin son causales: no miran al futuro)
    cum_high = win_high_df.groupby("day")["h"].cummax()
    cum_low = win_low_df.groupby("day")["l"].cummin()

    # Congelamos el rango en el valor final de la ventana asiática:
    # una vez pasada la hora de fin, el rango del día ya no cambia.
    # Para lograrlo sin mirar al futuro, guardamos el último valor
    # observado dentro de la ventana y lo propagamos con ffill dentro
    # del día (solo hacia adelante en el tiempo).
    asia_high_at_window = cum_high.where(in_window)
    asia_low_at_window = cum_low.where(in_window)

    asia_high_df = pd.DataFrame({"day": day, "v": asia_high_at_window})
    asia_low_df = pd.DataFrame({"day": day, "v": asia_low_at_window})

    asia_high = asia_high_df.groupby("day")["v"].ffill()
    asia_low = asia_low_df.groupby("day")["v"].ffill()

    asia_high.index = idx
    asia_low.index = idx

    # Antes de que la ventana asiática de HOY haya empezado a cerrar barras,
    # no hay rango disponible todavía -> NaN (se resuelve en NaN natural
    # porque ffill dentro del día no tiene nada previo que propagar).
    asia_mid = (asia_high + asia_low) / 2.0

    return asia_high, asia_low, asia_mid


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, asia_start_hour, asia_end_hour, atr_period, k_break, max_bars):
    asia_high, asia_low, asia_mid = _asian_range(df, asia_start_hour, asia_end_hour)
    atr = _atr(df, atr_period)

    asia_range_width = asia_high - asia_low

    # Amplitud de rango por día: tomamos el último valor de asia_range_width
    # de cada día (el rango ya está congelado tras la ventana), y calculamos
    # la mediana de las 20 sesiones asiáticas PREVIAS (excluyendo la actual)
    # usando solo información ya conocida en cada barra.
    day = df.index.normalize()
    width_by_bar = pd.DataFrame({"day": day, "w": asia_range_width})
    # último valor de rango conocido hasta la barra actual, por día:
    daily_last_known = width_by_bar.groupby("day")["w"].transform("last")
    # serie de un valor por día (para construir la mediana histórica)
    daily_series = width_by_bar.drop_duplicates(subset="day", keep="last").set_index("day")["w"]
    daily_series = daily_series.sort_index()
    # mediana de las 20 sesiones previas (shift(1) para excluir el día actual)
    median_prev20 = daily_series.rolling(window=20, min_periods=5).median().shift(1)
    median_prev20_aligned = day.map(median_prev20)
    median_prev20_series = pd.Series(median_prev20_aligned, index=df.index)

    threshold_low = asia_low - k_break * atr
    stop_low = asia_low - 3.0 * k_break * atr

    range_compressed = asia_range_width < median_prev20_series

    out = pd.DataFrame(
        {
            "asia_high": asia_high,
            "asia_low": asia_low,
            "asia_mid": asia_mid,
            "asia_range_width": asia_range_width,
            "median_prev20_width": median_prev20_series,
            "range_compressed": range_compressed.astype(float),
            "atr": atr,
            "threshold_low": threshold_low,
            "stop_low": stop_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, asia_start_hour, asia_end_hour, atr_period, k_break, max_bars):
    ind = indicators(df, asia_start_hour, asia_end_hour, atr_period, k_break, max_bars)

    hours = df.index.hour
    outside_asia = hours >= asia_end_hour

    close = df["close"]

    valid = (
        ind["asia_low"].notna()
        & ind["atr"].notna()
        & ind["median_prev20_width"].notna()
        & outside_asia
    )

    entry_condition = (
        valid
        & (ind["range_compressed"] > 0.5)
        & (close < ind["threshold_low"])
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    entry_pos = -1

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    mid_arr = ind["asia_mid"].to_numpy()
    stop_arr = ind["stop_low"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            take_profit = close_arr[i] > mid_arr[i] if not np.isnan(mid_arr[i]) else False
            time_stop = bars_in_position >= max_bars
            hard_stop = close_arr[i] < stop_arr[i] if not np.isnan(stop_arr[i]) else False

            if take_profit or time_stop or hard_stop:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                entry_pos = -1
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0
            entry_pos = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits