import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_dias": (10, 60, "int"),
    "ratio_bajo": (0.2, 0.6, "float"),
    "hold_bars": (2, 10, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}


def _tod_median_prior(volume, barras_por_dia, ventana_dias):
    """Mediana del volumen para la misma barra-del-dia en las 'ventana_dias'
    sesiones previas, usando solo informacion anterior a la barra actual."""
    n = len(volume)
    vol = volume.to_numpy(dtype=float)
    pos_en_dia = np.arange(n) % barras_por_dia

    out = np.full(n, np.nan)
    # Para cada posicion dentro del dia, procesamos su propia subserie temporal
    for p in range(barras_por_dia):
        idx = np.where(pos_en_dia == p)[0]
        if idx.size == 0:
            continue
        serie = vol[idx]
        # mediana movil sobre las 'ventana_dias' observaciones previas (excluye la actual)
        s = pd.Series(serie)
        med_prior = s.shift(1).rolling(window=ventana_dias, min_periods=max(3, ventana_dias // 3)).median()
        out[idx] = med_prior.to_numpy()
    return out


def _atr14_prior(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    # ATR "previo" respecto a la barra de entrada: se calcula con datos hasta la barra de señal
    return atr


def indicators(df, ventana_dias, ratio_bajo, hold_bars, tp_atr):
    barras_por_dia = 13  # sesion ndx ~ 6.5h en 30min => 13 barras/dia

    volume = df["volume"]
    n = len(df)

    if n < barras_por_dia * 2:
        m_t = pd.Series(np.nan, index=df.index)
    else:
        m_t = pd.Series(_tod_median_prior(volume, barras_por_dia, ventana_dias), index=df.index)

    ratio_vol = volume / m_t

    atr14 = _atr14_prior(df)

    out = pd.DataFrame(index=df.index)
    out["m_t"] = m_t
    out["ratio_vol"] = ratio_vol
    out["atr14"] = atr14
    out["retroceso"] = (df["close"] < df["open"]).astype(int)
    return out


def generate_signals(df, ventana_dias, ratio_bajo, hold_bars, tp_atr):
    ind = indicators(df, ventana_dias, ratio_bajo, hold_bars, tp_atr)

    ratio_vol = ind["ratio_vol"]
    atr14 = ind["atr14"]

    close = df["close"]
    open_ = df["open"]
    n = len(df)

    condicion_barra_t = (ratio_vol < ratio_bajo) & (close < open_)
    condicion_barra_t = condicion_barra_t.fillna(False)

    # La señal calculada en la barra t se ejecuta en la apertura de t+1
    entradas = condicion_barra_t.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entradas.to_numpy())[0]

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()
    atr_arr = atr14.to_numpy()

    ultima_salida_pendiente = -1

    for i in entry_idx:
        if i >= n:
            continue
        # ATR previo: el correspondiente a la barra de señal (t = i-1), ya conocido antes de operar
        atr_ref = atr_arr[i - 1] if i - 1 >= 0 else np.nan
        if np.isnan(atr_ref) or atr_ref <= 0:
            continue

        entries.iloc[i] = True
        precio_entrada = open_arr[i]

        limite = min(i + hold_bars, n - 1)
        idx_salida = limite  # salida por tiempo, por defecto

        for j in range(i, limite + 1):
            ret = close_arr[j] - precio_entrada
            if ret >= tp_atr * atr_ref or ret <= -2.0 * tp_atr * atr_ref:
                idx_salida = j
                break

        exits.iloc[idx_salida] = True

    return entries, exits