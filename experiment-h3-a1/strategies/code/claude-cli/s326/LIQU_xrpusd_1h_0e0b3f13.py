import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (3, 6, "int"),
    "caida_mult": (0.5, 2.5, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "ma_exit": (5, 40, "int"),
    "hold_max": (4, 48, "int"),
}


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, n_down, caida_mult, vol_mult, ma_exit, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr24 = _atr(df, 24)

    # secuencia estrictamente descendente de cierres, longitud n_down
    down_step = (close < close.shift(1)).astype(int)
    # racha actual de bajadas consecutivas
    grp = (down_step == 0).cumsum()
    down_streak = down_step.groupby(grp).cumsum()

    seq_start_idx = down_streak.apply(lambda x: x)  # placeholder para claridad
    # retorno acumulado sobre las n_down barras (close actual vs close hace n_down barras)
    cum_ret = close / close.shift(n_down) - 1.0
    # ATR de referencia: medido en la barra anterior al inicio de la secuencia (n_down barras atras)
    atr_ref = atr24.shift(n_down)

    caida_umbral = -caida_mult * (atr_ref / close.shift(n_down))

    vol_media48 = volume.rolling(48, min_periods=48).mean()
    vol_ratio = volume / vol_media48

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    ma_salida = close.rolling(ma_exit, min_periods=ma_exit).mean()

    # maximo de la secuencia bajista: max(high) de las ultimas n_down barras
    max_secuencia = high.rolling(n_down, min_periods=n_down).max()
    min_entrada_ref = low.rolling(n_down, min_periods=n_down).min()

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["cum_ret_ndown"] = cum_ret
    out["atr24"] = atr24
    out["caida_umbral"] = caida_umbral
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango
    out["ma_salida"] = ma_salida
    out["max_secuencia"] = max_secuencia
    out["min_entrada_ref"] = min_entrada_ref
    return out


def generate_signals(df, n_down, caida_mult, vol_mult, ma_exit, hold_max):
    close = df["close"]
    ind = indicators(df, n_down, caida_mult, vol_mult, ma_exit, hold_max)

    cond_secuencia = ind["down_streak"] >= n_down
    cond_caida = ind["cum_ret_ndown"] < ind["caida_umbral"]
    cond_volumen = ind["vol_ratio"] > vol_mult
    cond_rango = ind["pos_en_rango"] < 0.33

    setup = cond_secuencia & cond_caida & cond_volumen & cond_rango
    setup = setup.fillna(False)

    # entrada en la apertura de la barra siguiente: la senal se evalua en t
    # y el backtest la ejecuta en open de t+1 (comportamiento estandar del framework)
    entries = setup

    # niveles de referencia fijados en el momento del setup (sin repintado futuro)
    max_secuencia = ind["max_secuencia"]
    min_entrada = ind["min_entrada_ref"]
    atr24 = ind["atr24"]
    stop_nivel = min_entrada - 1.5 * atr24

    # propagar los niveles de la ultima senal activa hacia adelante para evaluar la salida
    nivel_max_activo = max_secuencia.where(entries).ffill()
    nivel_stop_activo = stop_nivel.where(entries).ffill()

    # barras transcurridas desde la ultima entrada
    idx_pos = pd.Series(np.arange(len(df)), index=df.index)
    idx_entrada = idx_pos.where(entries).ffill()
    barras_desde_entrada = idx_pos - idx_entrada

    cond_reversion = close > nivel_max_activo
    cond_ma = close > ind["ma_salida"]
    cond_tiempo = barras_desde_entrada >= hold_max
    cond_stop = close < nivel_stop_activo

    exits = (cond_reversion | cond_ma | cond_tiempo | cond_stop).fillna(False)

    return entries, exits