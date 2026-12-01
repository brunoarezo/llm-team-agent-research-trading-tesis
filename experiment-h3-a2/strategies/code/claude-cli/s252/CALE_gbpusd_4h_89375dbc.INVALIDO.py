import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.5, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
    "min_ops_medio": (100, 200, "int"),
    "pos_rango": (0.20, 0.45, "float"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, umbral_ret, n_atr, hold_bars, min_ops_medio, pos_rango):
    idx = df.index
    is_friday = pd.Series(idx.dayofweek == 4, index=idx)

    atr = _atr(df, n_atr)

    # Contador de barras dentro de la sesion del viernes (1 = primera barra
    # del viernes, 2 = segunda, ...), usando solo informacion pasada/actual.
    day_change = (idx.date != pd.Series(idx.date, index=idx).shift(1))
    day_change.iloc[0] = True
    friday_group_id = (day_change & is_friday).cumsum()
    bar_in_friday = pd.Series(np.where(is_friday, 1, 0), index=idx)
    bar_in_friday = bar_in_friday.groupby(
        np.where(is_friday, friday_group_id, -1)
    ).cumsum()
    bar_in_friday = pd.Series(bar_in_friday, index=idx)
    bar_in_friday[~is_friday] = 0

    # Apertura de la sesion del viernes (primer open de cada viernes),
    # propagada hacia adelante solo dentro de barras ya cerradas.
    friday_open = df["open"].where(is_friday & (bar_in_friday == 1))
    friday_open = friday_open.ffill()
    friday_open = friday_open.where(is_friday)

    # Retorno acumulado de la sesion del viernes hasta la barra actual
    # (cerrada), en unidades de ATR.
    ret_desde_apertura = (df["close"] - friday_open) / atr
    ret_desde_apertura = ret_desde_apertura.where(is_friday)

    # Posicion del cierre dentro del rango high-low de la propia barra.
    rango = (df["high"] - df["low"]).replace(0, np.nan)
    pos_en_rango = (df["close"] - df["low"]) / rango

    # Proxy de "numero de operaciones por mitad de barra": usamos el
    # volumen de la propia barra (informacion ya cerrada), normalizado en
    # un rango estable via ranking movil, para no depender de escalas
    # absolutas de ticks/volumen del broker.
    ops_proxy = df["volume"].rolling(n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "is_friday": is_friday.astype(int),
            "bar_in_friday": bar_in_friday,
            "friday_open": friday_open,
            "ret_desde_apertura_atr": ret_desde_apertura,
            "pos_en_rango": pos_en_rango,
            "ops_proxy": ops_proxy,
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral_ret, n_atr, hold_bars, min_ops_medio, pos_rango):
    ind = indicators(df, umbral_ret, n_atr, hold_bars, min_ops_medio, pos_rango)

    is_friday = ind["is_friday"].astype(bool)
    ret_atr = ind["ret_desde_apertura_atr"]
    pos_en_rango = ind["pos_en_rango"]
    ops_proxy = ind["ops_proxy"]

    # Filtro de "debilidad": actividad (proxy de operaciones) dentro de un
    # rango moderado, evitando dias sin liquidez o con noticias extremas.
    filtro_actividad = (ops_proxy >= min_ops_medio) & (ops_proxy <= 2 * min_ops_medio)

    condicion_entrada = (
        is_friday
        & (ret_atr < -umbral_ret)
        & (pos_en_rango <= pos_rango)
        & filtro_actividad
        & ret_atr.notna()
        & pos_en_rango.notna()
        & ops_proxy.notna()
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    close = df["close"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    entries_arr = entries.to_numpy()

    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if entry_idx == -1 and entries_arr[i]:
            entry_idx = i
            entry_price = close[i]
            entry_atr = atr_arr[i]
            continue

        if entry_idx != -1:
            bars_held = i - entry_idx
            recuperado = False
            if not np.isnan(entry_atr) and entry_atr > 0 and not np.isnan(close[i]):
                recuperado = (close[i] - entry_price) / entry_atr >= umbral_ret

            if bars_held >= hold_bars or recuperado:
                exit_arr[i] = True
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits