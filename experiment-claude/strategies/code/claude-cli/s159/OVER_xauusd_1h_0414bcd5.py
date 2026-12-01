import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (15, 23, "int"),
    "ma_lento": (40, 200, "int"),
    "vent_actividad": (10, 60, "int"),
    "hold_bars": (4, 16, "int"),
    "k_stop": (0.5, 4.0, "float"),
}


def indicators(df, hora_entrada, ma_lento, vent_actividad, hold_bars, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Filtro de tendencia lenta
    sma_lento = close.rolling(window=ma_lento, min_periods=ma_lento).mean()

    # ATR(14) causal (true range calculado contra el cierre previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Máscara de la hora de cierre de barra objetivo (ventana de fin de NY, UTC)
    hour_mask = pd.Series(df.index.hour == hora_entrada, index=df.index)

    # Mediana móvil del volumen restringida a barras de esa misma hora
    # (subserie ordenada cronológicamente; el rolling solo mira hacia atrás,
    # de modo que no se usa información futura).
    vol_hora_sub = volume.where(hour_mask).dropna()
    vol_median_sub = vol_hora_sub.rolling(
        window=vent_actividad, min_periods=vent_actividad
    ).median()
    vol_median_hora = vol_median_sub.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_lento"] = sma_lento
    out["atr14"] = atr14
    out["hour_mask"] = hour_mask.astype(int)
    out["vol_median_hora"] = vol_median_hora
    out["volume"] = volume
    return out


def generate_signals(df, hora_entrada, ma_lento, vent_actividad, hold_bars, k_stop):
    ind = indicators(df, hora_entrada, ma_lento, vent_actividad, hold_bars, k_stop)

    close = df["close"]
    low = df["low"]

    hour_mask = ind["hour_mask"].astype(bool)
    trend_ok = close > ind["sma_lento"]
    vol_ok = df["volume"] < ind["vol_median_hora"]

    entry_cond = (
        hour_mask
        & trend_ok
        & vol_ok
        & ind["sma_lento"].notna()
        & ind["vol_median_hora"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond_vals = entry_cond.values
    close_vals = close.values
    low_vals = low.values
    atr_vals = ind["atr14"].values

    in_pos = False
    entry_low = None
    bars_held = 0

    n = len(df)
    for i in range(n):
        if in_pos:
            bars_held += 1
            atr_val = atr_vals[i]

            stop_hit = False
            if not np.isnan(atr_val):
                stop_level = entry_low - k_stop * atr_val
                if close_vals[i] < stop_level:
                    stop_hit = True

            time_exit = bars_held >= hold_bars

            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_pos = False
        else:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_pos = True
                entry_low = low_vals[i]
                bars_held = 0

    return entries, exits