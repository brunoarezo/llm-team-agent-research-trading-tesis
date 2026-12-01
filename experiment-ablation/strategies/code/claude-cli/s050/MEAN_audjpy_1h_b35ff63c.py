import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "std_window": (10, 40, "int"),
    "range_fraction": (0.15, 0.5, "float"),
    "recovery_frac": (0.2, 0.8, "float"),
    "atr_mult": (0.5, 4.0, "float"),
}


def indicators(df, k, std_window, range_fraction, recovery_frac, atr_mult):
    idx = df.index
    hour = idx.hour
    day = idx.floor("D")

    # Retorno acumulado de la sesión asiática (00:00-06:00 GMT), fijado desde
    # la apertura del día. day_open usa el primer dato del día, ya conocido
    # en todas las barras posteriores del mismo día -> sin lookahead.
    day_open = df.groupby(day)["open"].transform("first")

    # Cierre/alto/bajo de la última barra asiática (hora 5, cierra a las 06:00).
    # Se propaga hacia adelante SOLO dentro del mismo día (ffill = causal).
    asian_close_raw = df["close"].where(hour == 5)
    asian_high_raw = df["high"].where(hour == 5)
    asian_low_raw = df["low"].where(hour == 5)

    asian_close = asian_close_raw.groupby(day).ffill()
    asian_high = asian_high_raw.groupby(day).ffill()
    asian_low = asian_low_raw.groupby(day).ffill()

    asian_return = (asian_close - day_open) / day_open
    asian_range = (asian_high - asian_low).replace(0, np.nan)
    asian_position = (asian_close - asian_low) / asian_range

    # Serie diaria (una observación por sesión) con el retorno asiático ya
    # cerrado, para calcular la volatilidad de referencia de las últimas
    # `std_window` sesiones. Se desplaza un día para no usar la propia
    # sesión del día en su umbral.
    daily_return = asian_return.groupby(day).last()
    daily_std = daily_return.rolling(std_window, min_periods=std_window).std().shift(1)
    asian_std = pd.Series(daily_std.reindex(day).to_numpy(), index=idx)

    # ATR(20) causal estándar.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    # Precio de entrada: apertura de la primera barra europea (hora 7),
    # propagado (ffill causal) el resto del día para poder construir los
    # niveles de salida.
    entry_open_raw = df["open"].where(hour == 7)
    entry_price = entry_open_raw.groupby(day).ffill()

    # asian_return es negativo en el escenario de la tesis; recuperar una
    # fracción del movimiento sube el precio objetivo.
    recovery_target = entry_price * (1 - recovery_frac * asian_return)
    stop_level = entry_price - atr_mult * atr20
    threshold_level = -k * asian_std
    zscore = asian_return / asian_std.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "asian_return": asian_return,
            "asian_std": asian_std,
            "asian_position": asian_position,
            "atr20": atr20,
            "entry_price": entry_price,
            "recovery_target": recovery_target,
            "stop_level": stop_level,
            "threshold_level": threshold_level,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df, k, std_window, range_fraction, recovery_frac, atr_mult):
    ind = indicators(df, k, std_window, range_fraction, recovery_frac, atr_mult)
    idx = df.index
    hour = idx.hour
    day = idx.floor("D")

    is_entry_hour = hour == 7
    valid_std = ind["asian_std"] > 0
    strong_down_move = ind["asian_return"] <= -k * ind["asian_std"]
    lower_third = ind["asian_position"] <= range_fraction

    setup_today = valid_std & strong_down_move & lower_third
    entries = (is_entry_hour & setup_today).fillna(False).astype(bool)

    # Marca causal (running max dentro del día) de si ya hubo entrada hoy,
    # para condicionar las salidas intradía sin usar información futura.
    entered_today = entries.astype(float).groupby(day).cummax().astype(bool)

    recovered = df["close"] >= ind["recovery_target"]
    stopped = df["close"] <= ind["stop_level"]
    time_exit = hour == 15

    exits = (entered_today & (recovered | stopped | time_exit)).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits