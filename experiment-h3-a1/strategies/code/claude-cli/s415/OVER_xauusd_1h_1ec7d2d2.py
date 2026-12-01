import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 23, "int"),
    "vent_ref": (10, 80, "int"),
    "mult_calma": (0.5, 2.0, "float"),
    "hold_bars": (2, 15, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_cierre, vent_ref, mult_calma, hold_bars, stop_atr):
    hour = df.index.hour
    day = df.index.date

    true_range = _true_range(df)

    # ATR causal sobre las ultimas vent_ref barras (incluye la barra actual, no usa futuro)
    atr_vent_ref = true_range.rolling(vent_ref, min_periods=vent_ref).mean()

    # Mediana de "tics" (proxy: volumen) en ocurrencias previas de la misma hora,
    # excluyendo la barra actual (shift(1) dentro de cada grupo de hora).
    hour_series = pd.Series(hour, index=df.index)
    vol_median_same_hour_prev = (
        df.groupby(hour_series)["volume"]
        .transform(lambda s: s.shift(1).rolling(vent_ref, min_periods=vent_ref).median())
    )

    # Rango verdadero medio del dia en curso, acumulado hasta la barra actual (causal, no futuro)
    day_series = pd.Series(day, index=df.index)
    day_tr_mean_so_far = (
        true_range.groupby(day_series).transform(lambda s: s.expanding(min_periods=1).mean())
    )

    is_hora_cierre = pd.Series(hour == hora_cierre, index=df.index)

    cond_actividad = df["volume"] < vol_median_same_hour_prev
    cond_calma = day_tr_mean_so_far < (mult_calma * atr_vent_ref)

    señal_cruda = is_hora_cierre & cond_actividad & cond_calma
    señal_cruda = señal_cruda.fillna(False)

    # Precio y ATR de referencia en el momento de la señal, propagados hacia adelante
    # (excluyendo la propia barra de señal) durante la ventana de tenencia, para el stop.
    precio_entrada_ref = df["close"].where(señal_cruda)
    atr_entrada_ref = atr_vent_ref.where(señal_cruda)

    precio_entrada_prop = precio_entrada_ref.shift(1).ffill(limit=hold_bars)
    atr_entrada_prop = atr_entrada_ref.shift(1).ffill(limit=hold_bars)

    nivel_stop = precio_entrada_prop - stop_atr * atr_entrada_prop

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_vent_ref"] = atr_vent_ref
    out["vol_median_same_hour_prev"] = vol_median_same_hour_prev
    out["day_tr_mean_so_far"] = day_tr_mean_so_far
    out["is_hora_cierre"] = is_hora_cierre.astype(float)
    out["cond_actividad"] = cond_actividad.astype(float)
    out["cond_calma"] = cond_calma.astype(float)
    out["señal_cruda"] = señal_cruda.astype(float)
    out["nivel_stop"] = nivel_stop
    return out


def generate_signals(df, hora_cierre, vent_ref, mult_calma, hold_bars, stop_atr):
    ind = indicators(df, hora_cierre, vent_ref, mult_calma, hold_bars, stop_atr)

    entries = ind["señal_cruda"].astype(bool)
    entries = entries.fillna(False)
    entries.index = df.index

    # Salida por tiempo: hold_bars barras despues de la señal de entrada.
    salida_tiempo = entries.shift(hold_bars, fill_value=False)

    # Salida por stop: precio cae stop_atr * ATR por debajo del precio de entrada,
    # evaluado solo durante la ventana posterior a la entrada (nivel_stop ya excluye
    # la propia barra de señal mediante el shift interno en indicators).
    nivel_stop = ind["nivel_stop"]
    salida_stop = (df["low"] < nivel_stop) & nivel_stop.notna()

    exits = (salida_tiempo | salida_stop).fillna(False)
    exits.index = df.index

    return entries, exits