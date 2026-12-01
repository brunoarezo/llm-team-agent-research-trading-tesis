import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "lookback": (5, 40, "int"),
    "retroceso_min": (0.1, 0.8, "float"),
    "retroceso_max": (0.8, 2.0, "float"),
    "hold_bars": (3, 24, "int"),
}


def _atr(df, length=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(length, min_periods=length).mean()
    return atr


def indicators(df, ma_len, lookback, retroceso_min, retroceso_max, hold_bars):
    close = df["close"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    sma_prev = sma.shift(ma_len)

    atr14 = _atr(df, 14)

    # Máximo de las lookback barras previas a la barra actual (sin incluirla),
    # usando solo información ya cerrada.
    rolling_max_prev = close.shift(1).rolling(lookback, min_periods=lookback).max()

    retroceso_atr = (rolling_max_prev - close) / atr14

    hora = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["atr14"] = atr14
    out["rolling_max_prev"] = rolling_max_prev
    out["retroceso_atr"] = retroceso_atr
    out["hora"] = hora
    out["estructura_alcista"] = (close > sma) & (sma > sma_prev)
    out["stop_level"] = sma - 1.0 * atr14

    return out


def generate_signals(df, ma_len, lookback, retroceso_min, retroceso_max, hold_bars):
    hora_ini = 0
    ventana_horas = 7

    ind = indicators(df, ma_len, lookback, retroceso_min, retroceso_max, hold_bars)

    close = df["close"]
    hora = ind["hora"]
    hora_fin = (hora_ini + ventana_horas) % 24

    if hora_fin > hora_ini:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < hora_fin)

    estructura_alcista = ind["estructura_alcista"]
    retroceso_atr = ind["retroceso_atr"]

    retroceso_contenido = (retroceso_atr >= retroceso_min) & (retroceso_atr <= retroceso_max)

    valid = ind["sma"].notna() & ind["sma_prev"].notna() & ind["atr14"].notna() & ind["rolling_max_prev"].notna()

    entries = en_ventana & estructura_alcista & retroceso_contenido & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    rolling_max_prev_vals = ind["rolling_max_prev"].values
    stop_level_vals = ind["stop_level"].values
    entries_vals = entries.values

    in_position = False
    entry_idx = -1
    objetivo = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            objetivo_alcanzado = close_vals[i] > objetivo if not np.isnan(objetivo) else False
            stop_hit = (not np.isnan(stop_level_vals[i])) and (close_vals[i] < stop_level_vals[i])
            tiempo_cumplido = bars_held >= hold_bars

            if objetivo_alcanzado or stop_hit or tiempo_cumplido:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                objetivo = np.nan
                # permitir nueva entrada en la misma barra de salida si aplica
                if entries_vals[i]:
                    in_position = True
                    entry_idx = i
                    objetivo = rolling_max_prev_vals[i]
            continue

        if entries_vals[i]:
            in_position = True
            entry_idx = i
            objetivo = rolling_max_prev_vals[i]

    return entries, exits