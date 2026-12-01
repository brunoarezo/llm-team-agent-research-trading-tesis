import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 15, "int"),
    "n_corto": (5, 30, "int"),
    "n_largo": (20, 80, "int"),
    "hold_bars": (2, 8, "int"),
    "objetivo_atr": (0.5, 3.0, "float"),
}


def indicators(df, hora_entrada, n_corto, n_largo, hold_bars, objetivo_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_corto = close.rolling(n_corto, min_periods=n_corto).mean()
    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_corto = tr.rolling(n_corto, min_periods=n_corto).mean()

    dow = df.index.dayofweek  # 0=lunes ... 1=martes, 3=jueves
    hour = df.index.hour

    es_dia_objetivo = pd.Series(np.isin(dow, [1, 3]), index=df.index)
    es_hora_objetivo = pd.Series(hour == hora_entrada, index=df.index)

    retroceso = close.shift(1) < sma_corto.shift(1)
    sobre_tendencia = close > sma_largo

    out = pd.DataFrame(index=df.index)
    out["sma_corto"] = sma_corto
    out["sma_largo"] = sma_largo
    out["atr_corto"] = atr_corto
    out["es_dia_objetivo"] = es_dia_objetivo
    out["es_hora_objetivo"] = es_hora_objetivo
    out["retroceso"] = retroceso
    out["sobre_tendencia"] = sobre_tendencia
    return out


def generate_signals(df, hora_entrada, n_corto, n_largo, hold_bars, objetivo_atr):
    ind = indicators(df, hora_entrada, n_corto, n_largo, hold_bars, objetivo_atr)
    close = df["close"]
    n = len(df)

    valid = ind["sma_corto"].notna() & ind["sma_largo"].notna() & ind["atr_corto"].notna()

    entry_cond = (
        ind["es_dia_objetivo"]
        & ind["es_hora_objetivo"]
        & ind["retroceso"]
        & ind["sobre_tendencia"]
        & valid
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    atr_arr = ind["atr_corto"].to_numpy()
    entry_cond_arr = entry_cond.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret_acum = (close_arr[i] - entry_price) / entry_price
            objetivo_alcanzado = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and (close_arr[i] - entry_price) >= objetivo_atr * entry_atr
            )
            if bars_held >= hold_bars or objetivo_alcanzado:
                exits.iloc[i] = True
                in_position = False
                continue

        if (not in_position) and entry_cond_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    return entries, exits