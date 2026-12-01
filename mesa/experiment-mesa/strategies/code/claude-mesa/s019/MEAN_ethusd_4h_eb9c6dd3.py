import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dose": (1.0, 3.5, "float"),
    "vent": (15, 220, "int"),
    "recup": (0.15, 0.75, "float"),
    "obj": (0.15, 2.2, "float"),
    "hold": (2, 14, "int"),
}


def _operable_mask(df):
    # Barras cuya hora de apertura NO es 00:00
    return pd.Series(df.index.hour != 0, index=df.index)


def indicators(df, dose, vent, recup, obj, hold):
    open_ = df["open"]
    low = df["low"]
    high = df["high"]
    close = df["close"]

    operable = _operable_mask(df)

    # Excursion intra-barra a la baja, relativa a la apertura de la propia barra
    exc = (open_ - low) / open_
    exc_abs = open_ - low  # magnitud absoluta, usada para fijar el objetivo

    # sigma_exc = media movil de la excursion de las ultimas `vent` barras
    # OPERABLES, excluyendo la barra actual. Se calcula sobre el subconjunto
    # de barras operables (orden cronologico preservado) y luego se reindexa
    # de vuelta sobre el indice completo, sin usar informacion futura.
    exc_operable = exc[operable]
    sigma_operable = (
        exc_operable.shift(1)
        .rolling(window=vent, min_periods=max(5, vent // 4))
        .mean()
    )
    sigma_exc = sigma_operable.reindex(df.index).ffill()

    rango = (high - low)
    rango_valido = rango > 0
    recovery = (close - low) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["exc"] = exc
    out["exc_abs"] = exc_abs
    out["sigma_exc"] = sigma_exc
    out["recovery"] = recovery
    out["operable"] = operable
    out["rango_valido"] = rango_valido
    return out


def generate_signals(df, dose, vent, recup, obj, hold):
    ind = indicators(df, dose, vent, recup, obj, hold)

    close = df["close"]

    operable = ind["operable"].to_numpy()
    rango_valido = ind["rango_valido"].to_numpy()
    exc = ind["exc"].to_numpy()
    exc_abs = ind["exc_abs"].to_numpy()
    sigma_exc = ind["sigma_exc"].to_numpy()
    recovery = ind["recovery"].to_numpy()
    close_arr = close.to_numpy()

    sigma_ok = ~np.isnan(sigma_exc)
    recovery_ok = ~np.isnan(recovery)

    cond_a = sigma_ok & (exc >= dose * sigma_exc)
    cond_b = recovery_ok & (recovery >= recup)

    raw_entry = operable & rango_valido & cond_a & cond_b

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    target_price = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            if operable[i]:
                bars_held += 1
                if close_arr[i] >= target_price:
                    exits.iat[i] = True
                    in_position = False
                elif bars_held >= hold:
                    exits.iat[i] = True
                    in_position = False
        else:
            if raw_entry[i]:
                entries.iat[i] = True
                in_position = True
                entry_price = close_arr[i]
                target_price = entry_price + obj * exc_abs[i]
                bars_held = 0

    return entries, exits