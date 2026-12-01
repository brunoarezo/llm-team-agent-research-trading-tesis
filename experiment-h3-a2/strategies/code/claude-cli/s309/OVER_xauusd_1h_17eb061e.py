import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_debilidad": (0.1, 2.0, "float"),
    "salida_barras": (1, 12, "int"),
    "take_atr": (0.2, 3.0, "float"),
    "cierre_hora": (18, 23, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # ATR "diario equivalente": ventana en horas ~ atr_n * 24 barras horarias
    return tr.rolling(atr_n * 24, min_periods=atr_n).mean()


def indicators(df, atr_n, umbral_debilidad, salida_barras, take_atr, cierre_hora):
    idx = df.index
    dow = idx.dayofweek  # 0=lunes ... 4=viernes
    hour = idx.hour

    atr = _atr(df, atr_n)

    # Ancla del inicio de sesión del viernes: primera barra del viernes de cada semana.
    is_friday = dow == 4
    friday_group = idx.to_period("W").astype(str) + "_" + "FRI"
    # Precio de apertura de la sesión del viernes (primer close disponible del viernes)
    friday_first_close = df["close"].where(is_friday).groupby(friday_group.where(is_friday, None)).transform("first")

    friday_ret = (df["close"] - friday_first_close) / friday_first_close

    is_close_bar = is_friday & (hour == cierre_hora)

    weakness = friday_ret < -umbral_debilidad * (atr / df["close"])

    entry_signal = (is_close_bar & weakness).fillna(False)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["friday_first_close"] = friday_first_close
    out["friday_ret"] = friday_ret
    out["weakness_threshold"] = -umbral_debilidad * (atr / df["close"])
    out["is_close_bar"] = is_close_bar
    out["entry_signal"] = entry_signal
    return out


def generate_signals(df, atr_n, umbral_debilidad, salida_barras, take_atr, cierre_hora):
    ind = indicators(df, atr_n, umbral_debilidad, salida_barras, take_atr, cierre_hora)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(ind["entry_signal"].values)[0]

    close = df["close"].values
    atr_vals = ind["atr"].values

    dow = df.index.dayofweek.values
    prev_dow = pd.Series(dow).shift(1).values

    # Detecta barras de "reapertura": primera barra tras un hueco de fin de semana
    # (barra actual no es viernes/sabado, barra anterior sí lo era, o hay salto de dias)
    is_weekend_prev = np.isin(prev_dow, [4, 5, 6])
    is_not_weekend = ~np.isin(dow, [4, 5, 6])
    reopen_mask = is_not_weekend & is_weekend_prev
    reopen_positions = np.where(reopen_mask)[0]

    for pos in entry_idx_positions:
        if np.isnan(atr_vals[pos]):
            continue
        entry_price = close[pos]
        entries.iloc[pos] = True

        take_profit_level = entry_price + take_atr * atr_vals[pos]

        # localizar la primera reapertura estrictamente posterior a la entrada
        future_reopens = reopen_positions[reopen_positions > pos]
        if len(future_reopens) == 0:
            continue
        reopen_pos = future_reopens[0]

        target_exit_pos = reopen_pos + (salida_barras - 1)
        if target_exit_pos >= n:
            target_exit_pos = n - 1

        exit_pos = target_exit_pos
        for j in range(reopen_pos, min(target_exit_pos, n - 1) + 1):
            if close[j] >= take_profit_level:
                exit_pos = j
                break

        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits