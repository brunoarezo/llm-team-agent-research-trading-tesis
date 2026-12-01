import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (7, 30, "int"),
    "pct_compresion": (0.15, 0.40, "float"),
    "n_canal": (10, 60, "int"),
    "k_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_rango, pct_compresion, n_canal, k_atr):
    true_range = _true_range(df)
    atr = true_range.rolling(window=n_rango, min_periods=n_rango).mean()

    # Percentil rodante de los ultimos 250 valores de ATR, calculado solo
    # con datos hasta la barra actual (sin mirar al futuro).
    ventana_pct = 250
    atr_percentil_rank = atr.rolling(window=ventana_pct, min_periods=n_rango).apply(
        lambda x: (x[-1] <= x).mean(), raw=True
    )
    comprimido = atr_percentil_rank <= pct_compresion

    canal_max = df["high"].rolling(window=n_canal, min_periods=n_canal).max()
    canal_min = df["low"].rolling(window=n_canal, min_periods=n_canal).min()
    vol_medio_canal = df["volume"].rolling(window=n_canal, min_periods=n_canal).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_percentil_rank"] = atr_percentil_rank
    out["comprimido"] = comprimido.astype(float)
    out["canal_max"] = canal_max
    out["canal_min"] = canal_min
    out["vol_medio_canal"] = vol_medio_canal
    return out


def generate_signals(df, n_rango, pct_compresion, n_canal, k_atr):
    ind = indicators(df, n_rango, pct_compresion, n_canal, k_atr)

    # Todo lo usado para decidir en la barra t esta basado en barras cerradas
    # anteriores (shift(1)) salvo el cierre/volumen de la propia barra de
    # ruptura, que ya esta cerrado cuando se evalua la señal.
    comprimido_prev = ind["comprimido"].shift(1).fillna(0).astype(bool)
    canal_max_prev = ind["canal_max"].shift(1)
    canal_min_prev = ind["canal_min"].shift(1)
    vol_medio_prev = ind["vol_medio_canal"].shift(1)
    atr_actual = ind["atr"]

    ruptura_alcista = df["close"] > canal_max_prev
    confirmacion_volumen = df["volume"] > vol_medio_prev

    entries = comprimido_prev & ruptura_alcista & confirmacion_volumen
    entries = entries.fillna(False)

    # Salida: objetivo de k_atr * ATR de entrada por encima del precio de
    # entrada, o cierre por debajo del canal_min (stop por canal opuesto).
    # Se reconstruye barra a barra sin usar información futura: se recuerda
    # el precio de entrada y el ATR vigente al momento de entrar, y se
    # evalúa contra el precio/canal de cada barra posterior hasta que se
    # cumpla una condición o aparezca una nueva entrada.
    n = len(df)
    close_vals = df["close"].values
    canal_min_vals = ind["canal_min"].values
    atr_vals = atr_actual.values
    entries_vals = entries.values

    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    precio_entrada = np.nan
    objetivo = np.nan

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                precio_entrada = close_vals[i]
                atr_entrada = atr_vals[i]
                if np.isnan(atr_entrada):
                    atr_entrada = 0.0
                objetivo = precio_entrada + k_atr * atr_entrada
        else:
            stop_canal = canal_min_vals[i]
            precio_actual = close_vals[i]
            toca_objetivo = precio_actual >= objetivo
            toca_stop = (not np.isnan(stop_canal)) and (precio_actual < stop_canal)
            if toca_objetivo or toca_stop:
                exits[i] = True
                en_posicion = False
                precio_entrada = np.nan
                objetivo = np.nan

    exits_series = pd.Series(exits, index=df.index)

    return entries, exits_series