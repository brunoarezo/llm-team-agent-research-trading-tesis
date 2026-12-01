import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_barras": (3, 12, "int"),
    "caida_atr": (0.8, 3.5, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (3, 24, "int"),
    "stop_atr": (0.3, 2.0, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def indicators(df, caida_barras, caida_atr, vol_mult, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    atr14 = _atr(df, 14)

    # retorno acumulado de las caida_barras barras previas (sin incluir la barra actual más allá de su cierre)
    ret_acum = close.pct_change(periods=caida_barras)

    # umbral de desplome en unidades de retorno
    umbral_desplome = -caida_atr * (atr14 / close.shift(caida_barras))

    # actividad de tics: usamos volumen como proxy, media de las 40 barras previas (excluyendo la actual)
    vol_media_40 = volume.shift(1).rolling(window=40, min_periods=40).mean()
    vol_ratio = volume / vol_media_40

    vuelta_tramo = close > open_

    # máximo de las caida_barras barras del desplome (ventana que incluye la barra actual y las previas)
    max_desplome = close.rolling(window=caida_barras, min_periods=caida_barras).max()

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ret_acum"] = ret_acum
    out["umbral_desplome"] = umbral_desplome
    out["vol_ratio"] = vol_ratio
    out["vuelta_tramo"] = vuelta_tramo.astype(float)
    out["max_desplome"] = max_desplome
    return out


def generate_signals(df, caida_barras, caida_atr, vol_mult, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    ind = indicators(df, caida_barras, caida_atr, vol_mult, hold_bars, stop_atr)

    desplome_ok = ind["ret_acum"] < ind["umbral_desplome"]
    vol_ok = ind["vol_ratio"] > vol_mult
    vuelta_ok = (close > open_)

    entries = (desplome_ok & vol_ok & vuelta_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    max_desplome_arr = ind["max_desplome"].to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = ind["atr14"].to_numpy()

    for i in entry_idx:
        entry_low = low_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_low - stop_atr * entry_atr
        target_level = max_desplome_arr[i]

        j_end = min(i + hold_bars, n - 1)
        exit_pos = j_end  # por defecto: salida por tiempo (hold_bars)

        for j in range(i + 1, j_end + 1):
            c = close_arr[j]
            if not np.isnan(target_level) and c > target_level:
                exit_pos = j
                break
            if c < stop_level:
                exit_pos = j
                break

        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits