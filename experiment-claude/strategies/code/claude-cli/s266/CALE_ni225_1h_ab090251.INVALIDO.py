import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (60, 300, "int"),
    "umbral_z": (0.3, 3.0, "float"),
    "ma_largo": (100, 600, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, vol_n, umbral_z, ma_largo, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close_prev = close.shift(1)

    # Retorno horario "normal" (barra a barra), solo con info pasada.
    ret = np.log(close / close_prev)

    # Hueco de reapertura: log-retorno entre el cierre previo y la apertura
    # de la barra actual. Es grande cuando hay una interrupción larga
    # (fin de semana Tokio, pausa de mantenimiento nocturna).
    gap = np.log(open_ / close_prev)

    # Volatilidad reciente calculada SOLO con retornos ya cerrados antes de
    # la barra actual (shift adicional evita usar el retorno de la propia
    # barra dentro de su propia normalización).
    sigma = ret.rolling(vol_n, min_periods=vol_n).std().shift(1)
    sigma_safe = sigma.replace(0.0, np.nan)

    z_gap = gap / sigma_safe

    # Filtro de régimen: media móvil larga sobre el propio cierre de la barra.
    sma_regime = close.rolling(ma_largo, min_periods=ma_largo).mean()

    # ATR (ventana fija interna, no es parámetro libre) para el stop
    # estructural.
    tr = pd.concat(
        [
            (high - low),
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "gap": gap,
            "sigma": sigma,
            "z_gap": z_gap,
            "sma_regime": sma_regime,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, umbral_z, ma_largo, hold_bars, stop_atr):
    ind = indicators(df, vol_n, umbral_z, ma_largo, hold_bars, stop_atr)

    close = df["close"]
    low = df["low"]

    z_gap = ind["z_gap"]
    sma_regime = ind["sma_regime"]
    atr = ind["atr"]

    regime_ok = (close > sma_regime).fillna(False)
    gap_ok = (z_gap < -umbral_z).fillna(False)

    cond = (gap_ok & regime_ok).fillna(False).astype(bool)

    # Entrada en la apertura de la barra SIGUIENTE a la barra de reapertura
    # donde se detectó el hueco (así evitamos usar el cierre/ATR/regimen de
    # la propia barra de la señal antes de que exista).
    entries = cond.shift(1)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    idx = df.index
    bar_num = pd.Series(np.arange(n), index=idx, dtype="float64")

    # Referencias de la barra de entrada (low y ATR), propagadas hacia
    # adelante SOLO desde la última entrada ya ocurrida (sin mirar al futuro).
    entry_bar_num = bar_num.where(entries).ffill()
    entry_low_ref = low.where(entries).ffill()
    entry_atr_ref = atr.where(entries).ffill()

    bars_since_entry = bar_num - entry_bar_num

    time_exit = (bars_since_entry >= hold_bars).fillna(False).astype(bool)

    stop_level = entry_low_ref - stop_atr * entry_atr_ref
    stop_exit = (close < stop_level).fillna(False).astype(bool)

    in_trade_window = (bars_since_entry > 0).fillna(False).astype(bool)

    exits = (time_exit | stop_exit) & in_trade_window
    exits = exits.fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits