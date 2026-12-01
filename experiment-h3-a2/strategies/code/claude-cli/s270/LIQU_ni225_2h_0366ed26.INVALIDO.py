import numpy as np
import pandas as pd

PARAM_SPACE = {
    "caida_n": (2, 20, "int"),          # barras de 2h usadas para medir la caída acumulada
    "act_n": (10, 80, "int"),           # ventana base (barras) para el volumen "normal"
    "umbral_caida": (0.3, 3.0, "float"),  # multiplicador del ATR(20)/close (escalado por sqrt(caida_n))
    "act_mult": (1.05, 4.0, "float"),   # cuánto debe superar la actividad reciente a la base
    "hold_max": (3, 40, "int"),         # barras máximas de tenencia (varios días en 2h)
}


def _atr20(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(20).mean()


def indicators(df, caida_n, act_n, umbral_caida, act_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    # retorno acumulado de las últimas caida_n barras cerradas
    ret = close / close.shift(caida_n) - 1.0

    # volatilidad relativa (ATR de 20 barras, fijo, no es parámetro libre)
    atr20 = _atr20(df)
    atr_frac = atr20 / close

    # umbral de caída expresado en múltiplos de ATR/close, escalado por sqrt(n)
    # para que un retorno acumulado sobre caida_n barras se compare con una
    # volatilidad acumulada equivalente (evita que el umbral sea inalcanzable
    # o trivial según cuántas barras se acumulen)
    threshold = umbral_caida * atr_frac * np.sqrt(caida_n)

    # actividad relativa: volumen medio durante la ventana de caída frente al
    # volumen medio "normal" (ventana act_n)
    vol_recent_mean = volume.rolling(caida_n).sum() / caida_n
    vol_base_mean = volume.rolling(act_n).mean()
    act = vol_recent_mean / (vol_base_mean + 1e-12)

    pre_drop_close = close.shift(caida_n)

    out = pd.DataFrame(
        {
            "ret": ret,
            "atr_frac": atr_frac,
            "threshold": threshold,
            "act": act,
            "pre_drop_close": pre_drop_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, caida_n, act_n, umbral_caida, act_mult, hold_max):
    close = df["close"]
    ind = indicators(df, caida_n, act_n, umbral_caida, act_mult, hold_max)

    caida_cond = ind["ret"] < -ind["threshold"]
    act_cond = ind["act"] > act_mult
    panic = (caida_cond & act_cond).fillna(False)

    # la condición se evalúa con el cierre de la barra t (sin mirar la barra
    # en curso); la entrada se dispara en la barra siguiente, que ya recoge
    # la reapertura tras el hueco de apertura, no el rebote intradía
    entries = panic.shift(1).fillna(False).astype(bool)

    # nivel objetivo de salida: cierre previo a la caída, fijado en el
    # momento de la entrada y mantenido constante durante toda la tenencia
    pre_drop_close = ind["pre_drop_close"]
    entry_target = pre_drop_close.where(entries).ffill()

    idx = np.arange(len(df))
    entry_pos = pd.Series(
        np.where(entries.values, idx, np.nan), index=df.index
    ).ffill()
    bars_since_entry = idx - entry_pos.values

    hold_exit = bars_since_entry >= hold_max
    price_exit = (close > entry_target).values

    exits = pd.Series(hold_exit | price_exit, index=df.index).fillna(False)
    exits = (exits & ~entries).astype(bool)

    return entries, exits