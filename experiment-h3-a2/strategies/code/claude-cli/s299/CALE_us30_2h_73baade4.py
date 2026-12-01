import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_1": (0, 4, "int"),
    "dia_2": (0, 4, "int"),
    "ret_umbral": (-0.02, 0.02, "float"),
    "hold_bars": (2, 12, "int"),
    "lookback_max": (2, 12, "int"),
}


def _prev_day_return(df):
    day = df.index.normalize()
    daily_close = df["close"].groupby(day).last()
    daily_ret = daily_close.pct_change()
    # Mapear el retorno del día hábil anterior COMPLETO a cada barra del día actual.
    # Se usa shift(1) sobre la serie diaria para asegurar que solo el día ya
    # cerrado (anterior) se utilice, nunca el día en curso.
    prev_ret = daily_ret.shift(1)
    return day.map(prev_ret)


def indicators(df, dia_1, dia_2, ret_umbral, hold_bars, lookback_max):
    out = pd.DataFrame(index=df.index)

    dow = df.index.dayofweek
    out["dow"] = dow

    day = df.index.normalize()
    is_first_bar_of_day = pd.Series(day, index=df.index).ne(
        pd.Series(day, index=df.index).shift(1)
    )
    is_first_bar_of_day.iloc[0] = True
    out["is_first_bar_of_day"] = is_first_bar_of_day

    out["prev_day_return"] = _prev_day_return(df)

    dias_activos = {int(dia_1), int(dia_2)}
    out["dow_match"] = pd.Series(dow, index=df.index).isin(dias_activos)

    out["rolling_max_prev"] = (
        df["close"].shift(1).rolling(window=int(lookback_max), min_periods=1).max()
    )

    return out


def generate_signals(df, dia_1, dia_2, ret_umbral, hold_bars, lookback_max):
    ind = indicators(df, dia_1, dia_2, ret_umbral, hold_bars, lookback_max)

    cond_dow = ind["dow_match"]
    cond_first_bar = ind["is_first_bar_of_day"]
    cond_ret = ind["prev_day_return"] < ret_umbral

    entries = (cond_dow & cond_first_bar & cond_ret).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()
    rolling_max_prev = ind["rolling_max_prev"].to_numpy()

    hold = int(hold_bars)

    for i in entry_idx:
        exit_by_time = i + hold
        threshold = rolling_max_prev[i]
        exit_idx = None

        end = min(exit_by_time, n - 1)
        for j in range(i + 1, end + 1):
            if not np.isnan(threshold) and close[j] > threshold:
                exit_idx = j
                break

        if exit_idx is None:
            exit_idx = exit_by_time if exit_by_time < n else n - 1

        exits.iloc[exit_idx] = True

    return entries, exits