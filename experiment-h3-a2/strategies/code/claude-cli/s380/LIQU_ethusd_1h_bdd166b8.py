import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_act": (10, 60, "int"),
    "pct_act": (10.0, 40.0, "float"),
    "vent_rango": (10, 60, "int"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, vent_act, pct_act, vent_rango, hold_max):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    rango = high - low

    vol_umbral = volume.rolling(vent_act, min_periods=vent_act).quantile(pct_act / 100.0)
    vol_media = volume.rolling(vent_act, min_periods=vent_act).mean()
    rango_media = rango.rolling(vent_rango, min_periods=vent_rango).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["rango"] = rango
    out["vol_umbral"] = vol_umbral
    out["vol_media"] = vol_media
    out["rango_media"] = rango_media
    out["volume"] = volume
    return out


def generate_signals(df, vent_act, pct_act, vent_rango, hold_max):
    ind = indicators(df, vent_act, pct_act, vent_rango, hold_max)

    volume = ind["volume"]
    ret = ind["ret"]
    rango = ind["rango"]
    vol_umbral = ind["vol_umbral"]
    vol_media = ind["vol_media"]
    rango_media = ind["rango_media"]

    cond_base = (
        (volume < vol_umbral)
        & (ret < 0)
        & (rango < rango_media)
    )
    cond_base = cond_base.fillna(False)

    volume_return = volume > vol_media
    volume_return = volume_return.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if volume_return.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
            continue

        if cond_base.iloc[i]:
            # la entrada se marca en esta barra cerrada; el motor de backtest
            # ejecuta en la apertura de la barra siguiente usando esta señal
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits