import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_fix": (13, 16, "int"),          # hora UTC de la fijación vespertina de Londres
    "umbral_ret": (-0.5, 0.5, "float"),   # % retorno sesión europea, umbral (negativo o cercano a 0)
    "hold_bars": (2, 8, "int"),           # barras de 30min mantenidas tras la entrada
    "stop_atr": (1.0, 4.0, "float"),      # múltiplo de ATR(20) para stop de protección
    "atr_period": (10, 30, "int"),        # periodo del ATR
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, hora_fix, umbral_ret, hold_bars, stop_atr, atr_period):
    idx = df.index
    hora = idx.hour
    minuto = idx.minute

    # Barra objetivo de entrada: la barra inmediatamente anterior a la ventana
    # previa a la fijación. La ventana previa es la barra que cierra justo
    # antes de hora_fix:00, así que la barra de entrada es la anterior a esa,
    # es decir la barra cuyo cierre cae en (hora_fix - 1):30.
    es_barra_entrada = (hora == (hora_fix - 1) % 24) & (minuto == 30)

    # Apertura de la sesión europea: aproximamos a 07:00 UTC (Londres open).
    sesion_dia = idx.normalize()
    es_apertura_sesion = (hora == 7) & (minuto == 0)

    # Precio de referencia de apertura de sesión (forward-fill del último
    # valor conocido en cada día, sin mirar al futuro).
    open_sesion = df["open"].where(es_apertura_sesion)
    open_sesion = open_sesion.groupby(sesion_dia).ffill()

    ret_sesion = (df["close"] - open_sesion) / open_sesion * 100.0

    atr = _atr(df, atr_period)

    out = pd.DataFrame(index=idx)
    out["ret_sesion"] = ret_sesion
    out["atr"] = atr
    out["es_barra_entrada"] = es_barra_entrada.astype(int)
    out["umbral_ret"] = umbral_ret
    return out


def generate_signals(df, hora_fix, umbral_ret, hold_bars, stop_atr, atr_period):
    ind = indicators(df, hora_fix, umbral_ret, hold_bars, stop_atr, atr_period)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_barra_entrada = ind["es_barra_entrada"].astype(bool).to_numpy()
    ret_sesion = ind["ret_sesion"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada_idx = -1
    precio_entrada = np.nan
    stop_nivel = np.nan

    for i in range(n):
        if en_posicion:
            # Stop de protección: caída superior a stop_atr * ATR desde entrada
            if not np.isnan(stop_nivel) and low[i] < stop_nivel:
                exits_arr[i] = True
                en_posicion = False
                continue
            # Salida por tiempo: hold_bars tras la entrada
            if i - barra_entrada_idx >= hold_bars:
                exits_arr[i] = True
                en_posicion = False
                continue

        if not en_posicion:
            cond_barra = bool(es_barra_entrada[i])
            cond_ret = (not np.isnan(ret_sesion[i])) and (ret_sesion[i] < umbral_ret)
            cond_atr = not np.isnan(atr[i])
            if cond_barra and cond_ret and cond_atr:
                entries_arr[i] = True
                en_posicion = True
                barra_entrada_idx = i
                precio_entrada = close[i]
                stop_nivel = precio_entrada - stop_atr * atr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits