import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),          # periodo del ATR usado para normalizar el hueco y el stop
    "k_hueco": (0.1, 2.0, "float"),   # magnitud minima del hueco negativo, en unidades de ATR
    "n_regimen": (10, 100, "int"),    # periodo (en dias) de la SMA de regimen sobre cierres diarios
    "hold_bars": (2, 8, "int"),       # barras de 1h que se mantiene la posicion como maximo
    "k_stop": (0.5, 3.0, "float"),    # stop en multiplos de ATR por debajo de la entrada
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


def indicators(df, n_atr, k_hueco, n_regimen, hold_bars, k_stop):
    close = df["close"]
    open_ = df["open"]

    # ATR calculado con barras cerradas: se desplaza una barra para que, en la
    # barra de entrada, solo use informacion previa a esa barra.
    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_shifted = atr.shift(1)

    # Dias de calendario presentes en el indice (cada dia = una sesion de contado).
    days = pd.Series(df.index.date, index=df.index)
    prev_days = days.shift(1)
    is_first_bar = (days != prev_days) & prev_days.notna()

    # Cierre de la sesion anterior: ultimo close observado de cada dia,
    # desplazado un dia y mapeado a cada barra segun su fecha. Para la
    # primera barra del dia D, el dia D-1 ya esta completamente cerrado.
    daily_last_close = close.groupby(days).last()
    prev_session_close_by_day = daily_last_close.shift(1)
    prev_session_close = days.map(prev_session_close_by_day)
    prev_session_close.index = df.index

    # Hueco de apertura normalizado por ATR (barras cerradas).
    gap_norm = (open_ - prev_session_close) / atr_shifted

    # Filtro de regimen: SMA de cierres diarios, evaluada hasta el dia
    # anterior (shift(1)) para no usar el dia en curso, que aun no cerro.
    daily_sma = daily_last_close.rolling(n_regimen, min_periods=n_regimen).mean()
    daily_sma_prev = daily_sma.shift(1)
    sma_regimen = days.map(daily_sma_prev)
    sma_regimen.index = df.index

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_shifted"] = atr_shifted
    out["prev_session_close"] = prev_session_close
    out["gap_norm"] = gap_norm
    out["sma_regimen"] = sma_regimen
    out["close_menos_sma"] = close - sma_regimen
    out["is_first_bar"] = is_first_bar.astype(float)
    return out


def generate_signals(df, n_atr, k_hueco, n_regimen, hold_bars, k_stop):
    ind = indicators(df, n_atr, k_hueco, n_regimen, hold_bars, k_stop)
    close = df["close"]

    candidate = (
        (ind["is_first_bar"] > 0.5)
        & ind["gap_norm"].notna()
        & (ind["gap_norm"] < -k_hueco)
        & ind["sma_regimen"].notna()
        & (close > ind["sma_regimen"])
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    prev_close_arr = ind["prev_session_close"].to_numpy()
    atr_arr = ind["atr_shifted"].to_numpy()
    candidate_arr = candidate.to_numpy()

    in_position = False
    entry_bar = -1
    entry_price = np.nan
    entry_prev_session_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if candidate_arr[i]:
                in_position = True
                entry_bar = i
                entry_price = close_arr[i]
                entry_prev_session_close = prev_close_arr[i]
                entry_atr = atr_arr[i]
                entries[i] = True
        else:
            bars_held = i - entry_bar
            hit_time = bars_held >= hold_bars
            hit_recovery = (
                not np.isnan(entry_prev_session_close)
                and close_arr[i] >= entry_prev_session_close
            )
            hit_stop = (
                not np.isnan(entry_atr)
                and close_arr[i] <= entry_price - k_stop * entry_atr
            )
            if hit_time or hit_recovery or hit_stop:
                exits[i] = True
                in_position = False
                entry_bar = -1
                entry_price = np.nan
                entry_prev_session_close = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits