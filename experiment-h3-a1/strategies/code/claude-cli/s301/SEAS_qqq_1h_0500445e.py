import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_flujo": (0, 4, "int"),
    "barra_idx": (1, 6, "int"),
    "debil_k": (0.0, 1.5, "float"),
    "objetivo_k": (0.3, 3.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, dia_flujo, barra_idx, debil_k, objetivo_k, atr_period):
    idx = df.index
    session_date = pd.Series(idx.date, index=idx)

    # Numero de barra dentro de la sesion (0 = apertura de la sesion regular)
    bar_in_session = session_date.groupby(session_date).cumcount()

    # OHLC agregado por sesion diaria (a partir de las barras horarias)
    daily_open = df["open"].groupby(session_date).transform("first")
    daily_close_running = df["close"]
    # cierre final de la sesion: ultimo close observado en esa fecha, propagado
    daily_last_close = df.groupby(session_date)["close"].transform("last")

    # TR/ATR diario aproximado, calculado sobre barras horarias reagregadas a diario
    daily_high = df.groupby(session_date)["high"].transform("max")
    daily_low = df.groupby(session_date)["low"].transform("min")

    # Construimos series diarias unicas (una fila por fecha) para el ATR,
    # usando solo informacion ya materializada de sesiones pasadas.
    daily_df = pd.DataFrame({
        "date": session_date,
        "open": daily_open,
        "high": daily_high,
        "low": daily_low,
        "close": daily_last_close,
    }).drop_duplicates(subset="date").set_index("date")

    daily_tr = _true_range(daily_df)
    daily_atr = daily_tr.rolling(window=int(atr_period), min_periods=int(atr_period)).mean()

    # Debilidad de la sesion previa: close_prev - open_prev, expresado en ATR
    prev_close_minus_open = (daily_df["close"] - daily_df["open"]).shift(1)
    prev_atr = daily_atr.shift(1)
    debilidad_atr = prev_close_minus_open / prev_atr.replace(0, np.nan)

    # Mapear estos valores diarios (referidos a la sesion previa, ya cerrada) a cada barra intradia
    debilidad_atr_bar = session_date.map(debilidad_atr)
    atr_actual_bar = session_date.map(daily_atr)  # ATR(14) diario "hasta ayer" ya disponible al abrir hoy
    # como daily_atr en la fila de "hoy" usa datos hasta el cierre de "hoy", para uso intradia
    # necesitamos el ATR conocido al cierre de la sesion previa:
    atr_conocido_bar = session_date.map(daily_atr.shift(1))

    dow = pd.Series(idx.dayofweek, index=idx)

    out = pd.DataFrame(index=idx)
    out["bar_in_session"] = bar_in_session.values
    out["dow"] = dow.values
    out["debilidad_atr"] = debilidad_atr_bar.values
    out["atr_conocido"] = atr_conocido_bar.values
    out["session_date_code"] = pd.factorize(session_date.values)[0]
    return out


def generate_signals(df, dia_flujo, barra_idx, debil_k, objetivo_k, atr_period):
    ind = indicators(df, dia_flujo, barra_idx, debil_k, objetivo_k, atr_period)
    idx = df.index

    is_target_dow = ind["dow"] == int(dia_flujo)
    is_target_bar = ind["bar_in_session"] == int(barra_idx)
    is_weak_prev = ind["debilidad_atr"] <= -abs(debil_k)
    has_atr = ind["atr_conocido"].notna()

    entries = (is_target_dow & is_target_bar & is_weak_prev & has_atr).fillna(False)

    # Precio de entrada aproximado: close de la barra de entrada (usado solo para calcular
    # el objetivo intraday hacia adelante, sin usar datos futuros)
    entry_price = df["close"].where(entries)
    entry_price = entry_price.groupby(ind["session_date_code"].values).ffill()

    atr_for_target = ind["atr_conocido"].where(entries)
    atr_for_target = atr_for_target.groupby(ind["session_date_code"].values).ffill()

    target_price = entry_price + objetivo_k * atr_for_target

    # activo tras la entrada dentro de la misma sesion: True desde que hay entry_price valido
    in_position_mask = entry_price.notna()

    hit_target = in_position_mask & (df["close"] >= target_price)

    # Salida por fin de sesion: ultima barra de cada sesion
    session_codes = pd.Series(ind["session_date_code"].values, index=idx)
    is_last_bar_session = session_codes != session_codes.shift(-1)
    # nota: shift(-1) aqui compara con la barra siguiente solo para saber si la sesion
    # cambia, lo cual es una propiedad estructural del timestamp (conocida de antemano
    # por el calendario), no informacion de precio futuro.
    end_of_session = in_position_mask & is_last_bar_session.values

    exits = (hit_target | end_of_session).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits