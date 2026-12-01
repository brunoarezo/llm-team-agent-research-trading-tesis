import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entrada_slot": (0, 11, "int"),
    "salida_slot": (0, 11, "int"),
    "ret_filter_n": (10, 60, "int"),
    "percentil_alto": (50.0, 95.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, entrada_slot, salida_slot, ret_filter_n, percentil_alto, stop_atr):
    hora_entrada = int(entrada_slot) * 2
    hora_salida = int(salida_slot) * 2

    hours = df.index.hour
    is_entry_hour = pd.Series(hours == hora_entrada, index=df.index)
    is_exit_hour = pd.Series(hours == hora_salida, index=df.index)
    weekday_ok = pd.Series(df.index.dayofweek < 5, index=df.index)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno de sesion: cierre de la barra de hora_entrada frente al cierre
    # de la barra de hora_entrada del dia anterior (causal: pct_change dentro
    # de cada grupo de misma hora solo usa la observacion previa).
    hour_groups = pd.Series(hours, index=df.index)
    session_return_full = close.groupby(hour_groups).pct_change(1)
    session_return = session_return_full.where(is_entry_hour)

    # Umbral de percentil alto calculado SOLO con retornos de sesion pasados
    # (se excluye la observacion actual con shift(1) antes del rolling).
    entry_returns = session_return.dropna()
    shifted_entry_returns = entry_returns.shift(1)
    min_p = max(5, ret_filter_n // 3)
    threshold_sub = shifted_entry_returns.rolling(
        ret_filter_n, min_periods=min_p
    ).quantile(percentil_alto / 100.0)
    ret_threshold = threshold_sub.reindex(df.index)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["ret_threshold"] = ret_threshold
    out["atr"] = atr
    out["is_entry_hour"] = is_entry_hour.astype(int)
    out["is_exit_hour"] = is_exit_hour.astype(int)
    out["weekday_ok"] = weekday_ok.astype(int)
    return out


def generate_signals(df, entrada_slot, salida_slot, ret_filter_n, percentil_alto, stop_atr):
    ind = indicators(df, entrada_slot, salida_slot, ret_filter_n, percentil_alto, stop_atr)

    is_entry_hour = ind["is_entry_hour"].astype(bool)
    is_exit_hour = ind["is_exit_hour"].astype(bool)
    weekday_ok = ind["weekday_ok"].astype(bool)
    session_return = ind["session_return"]
    ret_threshold = ind["ret_threshold"]
    atr = ind["atr"]

    filter_ok = session_return <= ret_threshold
    entry_candidate = (
        is_entry_hour
        & weekday_ok
        & filter_ok
        & ret_threshold.notna()
        & session_return.notna()
    )

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_vals = atr.to_numpy()
    exit_hour_vals = is_exit_hour.to_numpy()
    entry_candidate_vals = entry_candidate.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan

    for i in range(n):
        just_exited = False

        if in_position:
            hit_stop = (not np.isnan(stop_level)) and (low[i] <= stop_level)
            if hit_stop:
                exits[i] = True
                in_position = False
                just_exited = True
            elif exit_hour_vals[i]:
                exits[i] = True
                in_position = False
                just_exited = True

        if (not in_position) and (not just_exited) and entry_candidate_vals[i]:
            a = atr_vals[i]
            if not np.isnan(a):
                entries[i] = True
                in_position = True
                stop_level = close[i] - stop_atr * a

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s