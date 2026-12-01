import numpy as np
import pandas as pd

# Ventanas fijas del fenomeno descrito (no son parametros libres porque no
# cambian la forma de la senal, solo fijan la escala de medicion):
#   - ATR_PERIOD: ventana del ATR(20) usado para normalizar retornos y para TP/SL
#   - MEDIAN_WINDOW: ventana de la mediana(200) usada para normalizar iliquidez
ATR_PERIOD = 20
MEDIAN_WINDOW = 200

PARAM_SPACE = {
    "iliq_mult": (1.2, 4.0, "float"),   # umbral del cociente iliquidez normalizada (i_z)
    "ret_atr": (0.2, 2.0, "float"),     # magnitud minima de la caida, en multiplos de ATR
    "tp_atr": (0.3, 2.5, "float"),      # objetivo de beneficio, en multiplos de ATR
    "sl_atr": (0.5, 4.0, "float"),      # stop de perdida, en multiplos de ATR
    "hold_bars": (3, 40, "int"),        # barras maximas en la operacion
}


def indicators(df, iliq_mult, ret_atr, tp_atr, sl_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = (high - low)

    # Iliquidez = movimiento de precio por unidad de actividad de tics (volumen).
    # Un movimiento informado reparte el rango entre muchas actualizaciones;
    # una cascada de stops mueve mucho rango con poca actividad -> iliquidez alta.
    illiquidity = rng / volume.clip(lower=1)

    # Normalizacion por la mediana movil de las ultimas MEDIAN_WINDOW barras
    # (solo pasado + barra actual, sin fuga de informacion futura).
    illiquidity_median = illiquidity.rolling(MEDIAN_WINDOW, min_periods=30).median()
    i_z = illiquidity / illiquidity_median.replace(0.0, np.nan)

    # ATR(20) clasico, usando el cierre previo (shift(1), dato pasado) para el TR.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    # Retorno de la barra en unidades de precio (comparable directamente con ATR,
    # que tambien esta en unidades de precio).
    bar_ret = close - open_

    # Posicion del cierre dentro del rango de la barra: 0 = cierre en el minimo
    # (agresion vendedora hasta el final), 1 = cierre en el maximo.
    close_pos = pd.Series(
        np.where(rng > 0, (close - low) / rng.replace(0.0, np.nan), 0.5),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "illiquidity": illiquidity,
            "illiquidity_median": illiquidity_median,
            "i_z": i_z,
            "atr": atr,
            "bar_ret": bar_ret,
            "close_pos": close_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, iliq_mult, ret_atr, tp_atr, sl_atr, hold_bars):
    ind = indicators(df, iliq_mult, ret_atr, tp_atr, sl_atr, hold_bars)

    # (a) impacto anormal: precio movido mucho por unidad de actividad de tics
    cond_illiquid = ind["i_z"] > iliq_mult
    # (b) cascada bajista de tamano relevante en unidades de ATR
    cond_down = ind["bar_ret"] < 0
    cond_size = ind["bar_ret"].abs() > (ret_atr * ind["atr"])
    # (c) cierre en la mitad baja del rango: la agresion vendedora fue la ultima
    cond_close_low = ind["close_pos"] < 0.5

    raw_entry = (cond_illiquid & cond_down & cond_size & cond_close_low).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atr_vals = ind["atr"].to_numpy(dtype=float)
    raw_entry_vals = raw_entry.to_numpy(dtype=bool)

    in_position = False
    entry_idx = -1
    target = np.nan
    stop = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                in_position = True
                entry_idx = i
                entry_price = close[i]
                target = entry_price + tp_atr * atr_vals[i]
                stop = entry_price - sl_atr * atr_vals[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            hit_tp = high[i] >= target
            hit_sl = low[i] <= stop
            timed_out = bars_held >= hold_bars
            if hit_tp or hit_sl or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target = np.nan
                stop = np.nan

    return entries, exits