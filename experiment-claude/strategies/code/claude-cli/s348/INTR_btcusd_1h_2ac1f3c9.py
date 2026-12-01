import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "atr_period": (10, 40, "int"),
    "take_atr": (0.5, 4.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, vol_lookback, atr_period, take_atr, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = df.index.hour

    log_ret = np.log(close / close.shift(1))

    # Retorno marcado solo en horas del bloque americano (14:00-21:00 UTC), 0 en el resto.
    is_us_hour = (hour >= 14) & (hour <= 21)
    us_ret = log_ret.where(pd.Series(is_us_hour, index=df.index), 0.0)

    # Suma rodante de 8 barras: en la barra de las 21:00 coincide exactamente con el bloque
    # 14:00-21:00 completo (solo usa la barra actual y las 7 anteriores, nunca futuras).
    american_block_rolling = us_ret.rolling(window=8, min_periods=8).sum()

    # Se traslada una barra hacia adelante para que el valor quede disponible justo en la
    # barra de las 22:00 (primera del bloque nocturno), usando solo información ya cerrada.
    american_block_sum = american_block_rolling.shift(1)

    # Volatilidad realizada (ventana puramente retrospectiva).
    realized_vol = log_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Percentil 80 histórico expandido, calculado SOLO con observaciones anteriores a la
    # barra actual (shift(1) adicional) para no usar el propio valor presente/futuro.
    vol_percentile_80 = (
        realized_vol.expanding(min_periods=vol_lookback * 2).quantile(0.8).shift(1)
    )

    # ATR clásico (True Range con cierre previo, media rodante retrospectiva).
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

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["american_block_sum"] = american_block_sum
    out["realized_vol"] = realized_vol
    out["vol_percentile_80"] = vol_percentile_80
    out["atr"] = atr
    out["hour"] = hour
    return out


def generate_signals(df, vol_lookback, atr_period, take_atr, stop_atr):
    ind = indicators(df, vol_lookback, atr_period, take_atr, stop_atr)

    hour = df.index.hour
    close = df["close"].values
    atr_arr = ind["atr"].values

    is_entry_hour = hour == 22
    cond_negative = ind["american_block_sum"] < 0
    cond_low_vol = ind["realized_vol"] < ind["vol_percentile_80"]

    raw_entry = (
        is_entry_hour
        & cond_negative.fillna(False)
        & cond_low_vol.fillna(False)
    )

    n = len(df)
    entries_arr = raw_entry.values.copy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr_ratio = np.nan  # (ATR en la entrada / precio de entrada)

    for i in range(n):
        if in_position:
            cum_ret = np.log(close[i] / entry_price)
            hit_take = cum_ret >= take_atr * entry_atr_ratio
            hit_stop = cum_ret <= -stop_atr * entry_atr_ratio
            hit_time = hour[i] == 8  # tope duro: cierre del bloque nocturno
            if hit_take or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr_ratio = np.nan
                # mientras está en posición no se evalúan nuevas entradas
                continue

        if (not in_position) and entries_arr[i]:
            atr_val = atr_arr[i]
            if np.isfinite(atr_val) and atr_val > 0 and close[i] > 0:
                in_position = True
                entry_price = close[i]
                entry_atr_ratio = atr_val / close[i]
            else:
                entries_arr[i] = False
        elif in_position:
            # ya hay posición abierta: no se permite apilar otra entrada
            entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits