import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (1.0, 3.0, "float"),            # umbral de shock: -k * std de retornos de esa barra horaria
    "H": (2, 6, "int"),                  # barras de 2h de horizonte de salida por tiempo
    "stop_mult": (1.0, 3.0, "float"),    # multiplicador de la amplitud de la barra de cierre para el stop
    "lookback": (15, 45, "int"),         # nº de sesiones para el std/mediana de referencia
    "recovery_mult": (0.5, 1.5, "float"),# fracción del movimiento que debe recuperarse para salir antes
}


def indicators(df, k, H, stop_mult, lookback, recovery_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Retorno de cada barra de 2h
    ret = close.pct_change()

    # Primera barra de cada sesión (día): compara la fecha actual con la fecha
    # de la barra ANTERIOR, nunca con la siguiente -> no usa información futura.
    dates = pd.Series(df.index.date, index=df.index)
    is_first_bar = (dates != dates.shift(1)).astype(float)
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = 0.0

    # Slot horario del día al que pertenece cada barra de 2h (ej. la barra de
    # cierre de sesión siempre cae en el mismo slot). Se usa para comparar
    # cada barra contra su propio histórico ("esa misma barra horaria").
    hour = pd.Series(df.index.hour, index=df.index)
    min_p = max(5, lookback // 3)

    # Desviación típica y mediana de volumen de CADA slot horario, calculadas
    # solo con datos pasados de ese mismo slot (rolling + shift dentro del
    # grupo, sin bfill/interpolate ni centrado).
    ret_std_hour = ret.groupby(hour).transform(
        lambda s: s.rolling(lookback, min_periods=min_p).std().shift(1)
    )
    vol_median_hour = volume.groupby(hour).transform(
        lambda s: s.rolling(lookback, min_periods=min_p).median().shift(1)
    )

    # Información de la barra anterior (la potencial barra de cierre de la
    # sesión previa), disponible sin mirar al futuro.
    prev_ret = ret.shift(1)
    prev_vol = volume.shift(1)
    prev_ret_std = ret_std_hour.shift(1)
    prev_vol_median = vol_median_hour.shift(1)

    prev_open = open_.shift(1)
    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_bar_range = prev_high - prev_low

    entry_threshold = -k * prev_ret_std

    # Nivel al que el precio "recupera por completo" (o la fracción indicada
    # por recovery_mult) el movimiento de la barra de cierre previa.
    recovery_target = prev_close + recovery_mult * (prev_open - prev_close)

    # Stop = precio de entrada (open de la barra actual) menos stop_mult
    # veces la amplitud de la barra de cierre previa.
    stop_level = open_ - stop_mult * prev_bar_range

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["is_first_bar"] = is_first_bar
    out["prev_ret"] = prev_ret
    out["prev_vol"] = prev_vol
    out["prev_ret_std"] = prev_ret_std
    out["prev_vol_median"] = prev_vol_median
    out["entry_threshold"] = entry_threshold
    out["prev_bar_range"] = prev_bar_range
    out["recovery_target"] = recovery_target
    out["stop_level"] = stop_level
    out["H_bars"] = float(H)
    return out


def generate_signals(df, k, H, stop_mult, lookback, recovery_mult):
    ind = indicators(df, k, H, stop_mult, lookback, recovery_mult)

    valid = (
        ind["prev_ret"].notna()
        & ind["prev_vol"].notna()
        & ind["prev_ret_std"].notna()
        & ind["prev_vol_median"].notna()
    )

    entries = (
        (ind["is_first_bar"] > 0.5)
        & (ind["prev_ret"] < ind["entry_threshold"])
        & (ind["prev_vol"] > ind["prev_vol_median"])
        & valid
    ).fillna(False).astype(bool)

    n = len(df)
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    recovery_target = ind["recovery_target"].to_numpy()
    stop_level = ind["stop_level"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    H_int = int(H)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        target = recovery_target[i]
        stop = stop_level[i]
        last_j = min(i + H_int, n - 1)
        exit_pos = last_j  # salida por tiempo por defecto

        for j in range(i + 1, last_j + 1):
            lo = low[j]
            hi = high[j]
            if not np.isnan(lo) and lo <= stop:
                exit_pos = j
                break
            if not np.isnan(hi) and hi >= target:
                exit_pos = j
                break

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits