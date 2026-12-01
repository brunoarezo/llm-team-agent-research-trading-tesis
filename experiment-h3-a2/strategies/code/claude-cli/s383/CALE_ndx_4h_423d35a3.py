import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 100, "int"),
    "hold_bars": (3, 30, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, sma_n, hold_bars, tp_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Día calendario de cada barra (dato conocido en el momento, no futuro).
    day = pd.Series(df.index.normalize(), index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Usamos solo comparaciones con la barra ANTERIOR (shift(1), pasado),
    # nunca con la siguiente: evitamos cualquier shift(-n).
    is_new_day = day.ne(day.shift(1))

    monday_start = is_new_day & (dow == 0)   # primera barra del lunes
    tuesday_start = is_new_day & (dow == 1)  # primera barra del martes -> el lunes ya cerró

    # Close del viernes previo: es el close de la barra inmediatamente anterior
    # a la primera barra del lunes (prev_close en monday_start), propagado hacia
    # adelante (ffill) solo con información ya conocida hasta que se actualice
    # en el siguiente lunes.
    friday_close_raw = prev_close.where(monday_start)
    friday_close_ref = friday_close_raw.ffill()

    # Close del lunes (su última barra) solo se conoce con certeza al llegar
    # la primera barra del martes: es el prev_close de esa barra.
    monday_close_raw = prev_close.where(tuesday_start)
    monday_close_ref = monday_close_raw.ffill()

    return pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "prev_close": prev_close,
            "friday_close_ref": friday_close_ref,
            "monday_close_ref": monday_close_ref,
            "dow": dow.astype(float),
            "tuesday_start": tuesday_start.astype(float),
        },
        index=df.index,
    )


def generate_signals(df, sma_n, hold_bars, tp_atr, atr_n):
    ind = indicators(df, sma_n, hold_bars, tp_atr, atr_n)

    close_vals = df["close"].values
    tuesday_start = ind["tuesday_start"].astype(bool).values
    friday_close_ref = ind["friday_close_ref"].values
    prev_close = ind["prev_close"].values
    sma_vals = ind["sma"].values
    atr_vals = ind["atr"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cum_return = close_vals[i] - entry_price
            tp_level = tp_atr * entry_atr if not np.isnan(entry_atr) else np.inf
            hit_tp = (not np.isnan(entry_atr)) and (cum_return >= tp_level)
            time_exit = bars_held >= hold_bars

            if hit_tp or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
            continue

        # No hay posición abierta: evaluamos la condición al llegar la
        # primera barra del martes, momento en que el retorno del lunes
        # (ya cerrado) queda plenamente conocido, sin usar nada futuro.
        if tuesday_start[i]:
            monday_close = prev_close[i]
            fclose = friday_close_ref[i]
            sma_val = sma_vals[i]

            if (
                not np.isnan(monday_close)
                and not np.isnan(fclose)
                and not np.isnan(sma_val)
            ):
                monday_negative = monday_close < fclose
                above_sma = close_vals[i] > sma_val

                if monday_negative and above_sma:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_price = close_vals[i]
                    entry_atr = atr_vals[i]

    return entries, exits