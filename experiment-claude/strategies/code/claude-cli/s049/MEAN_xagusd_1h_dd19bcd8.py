import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fix_hour": (7, 15, "int"),
    "atr_n": (10, 60, "int"),
    "k": (0.8, 3.0, "float"),
    "take": (0.2, 1.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, fix_hour, atr_n, k, take, hold_bars):
    ret = df["close"].pct_change()

    # Desviación típica de retornos horarios (usando solo información pasada)
    vol = ret.rolling(window=atr_n, min_periods=atr_n).std().shift(1)

    is_fix_bar = (df.index.hour == fix_hour).astype(int)
    is_fix_bar = pd.Series(is_fix_bar, index=df.index)

    # Retorno de la barra de fijación (solo definido si la barra actual es la del fix)
    fix_ret = ret.where(is_fix_bar == 1)

    # Umbral de desplazamiento adverso (negativo)
    threshold = -k * vol

    # Señal cruda: la barra de fijación cerró por debajo del umbral
    fix_shock = (fix_ret < threshold).astype(float)
    fix_shock = fix_shock.where(is_fix_bar == 1, other=np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["is_fix_bar"] = is_fix_bar
    out["fix_ret"] = fix_ret
    out["threshold"] = threshold
    out["fix_shock"] = fix_shock
    return out


def generate_signals(df, fix_hour, atr_n, k, take, hold_bars):
    ind = indicators(df, fix_hour, atr_n, k, take, hold_bars)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    shock = ind["fix_shock"].fillna(0.0).to_numpy() == 1.0
    vol = ind["vol"].to_numpy()
    close = df["close"].to_numpy()
    hours = df.index.hour.to_numpy()

    # Entrada: en la barra siguiente a una barra de fijación con desplazamiento anómalo bajista
    entry_flags = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if shock[i] and not np.isnan(vol[i]):
            entry_flags[i + 1] = True

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_vol = np.nan

    for i in range(n):
        if not in_position:
            if entry_flags[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_vol = vol[entry_idx - 1] if entry_idx - 1 >= 0 else np.nan
        else:
            bars_held = i - entry_idx
            recovered = False
            if not np.isnan(entry_vol) and entry_price != 0:
                cum_ret = (close[i] - entry_price) / entry_price
                recovered = cum_ret >= take * entry_vol

            # Salida forzosa al final de sesión americana (aprox. hora 21 UTC)
            end_of_session = hours[i] == 21

            if bars_held >= hold_bars or recovered or end_of_session:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_vol = np.nan

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits