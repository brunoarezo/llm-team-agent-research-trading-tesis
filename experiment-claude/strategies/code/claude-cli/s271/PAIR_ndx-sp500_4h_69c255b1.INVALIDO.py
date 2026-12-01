import pandas as pd
import numpy as np

PARAM_SPACE = {
    "disp_n": (10, 60, "int"),        # ventana de acumulación de dispersión (rango normalizado)
    "vol_n": (20, 120, "int"),        # ventana para el nivel "normal" de rango por barra
    "disp_ratio": (1.05, 2.0, "float"),  # asimetría mínima de dispersión para entrar
    "exit_ratio": (0.8, 1.2, "float"),   # asimetría de dispersión por debajo de la cual se sale
    "hold_max": (10, 80, "int"),      # barras máximas en posición (salida por tiempo)
}


def indicators(df_a, df_b, disp_n, vol_n, disp_ratio, exit_ratio, hold_max):
    # df_a = ndx, df_b = sp500. Todo causal: solo rolling / pct_change hacia atrás.
    rng_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    rng_b = (df_b["high"] - df_b["low"]) / df_b["close"]

    # Dispersión acumulada de las últimas disp_n barras cerradas.
    disp_a = rng_a.rolling(disp_n).sum()
    disp_b = rng_b.rolling(disp_n).sum()

    # Nivel "normal" de rango por barra en una ventana más larga (vol_n).
    vol_avg_a = rng_a.rolling(vol_n).mean().replace(0.0, np.nan)
    vol_avg_b = rng_b.rolling(vol_n).mean().replace(0.0, np.nan)

    # Dispersión normalizada: cuántas veces el rango típico se ha acumulado.
    disp_norm_a = disp_a / (vol_avg_a * disp_n)
    disp_norm_b = disp_b / (vol_avg_b * disp_n)

    ratio_ab = disp_norm_a / disp_norm_b  # ndx sobreagitado si > 1
    ratio_ba = disp_norm_b / disp_norm_a  # sp500 sobreagitado si > 1

    # Retorno relativo de ndx frente a sp500 en la misma ventana disp_n (causal).
    ret_a = df_a["close"].pct_change(disp_n)
    ret_b = df_b["close"].pct_change(disp_n)
    ret_rel = ret_a - ret_b

    out = pd.DataFrame(index=df_a.index)
    out["rng_a"] = rng_a
    out["rng_b"] = rng_b
    out["disp_a"] = disp_a
    out["disp_b"] = disp_b
    out["vol_avg_a"] = vol_avg_a
    out["vol_avg_b"] = vol_avg_b
    out["disp_norm_a"] = disp_norm_a
    out["disp_norm_b"] = disp_norm_b
    out["ratio_ab"] = ratio_ab
    out["ratio_ba"] = ratio_ba
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ret_rel"] = ret_rel
    out["disp_ratio_threshold"] = disp_ratio
    out["exit_ratio_threshold"] = exit_ratio
    out["hold_max_bars"] = hold_max
    return out


def generate_signals(df_a, df_b, disp_n, vol_n, disp_ratio, exit_ratio, hold_max):
    ind = indicators(df_a, df_b, disp_n, vol_n, disp_ratio, exit_ratio, hold_max)

    ratio_ab = ind["ratio_ab"]
    ratio_ba = ind["ratio_ba"]
    ret_rel = ind["ret_rel"]

    # --- Entradas ---
    # ndx sobreagitado (más dispersión que sp500) pero rezagado en precio -> venta
    # mecánica concentrada en ndx -> se espera reversión al alza de ndx vs sp500 ->
    # largo el spread (comprar ndx, vender sp500).
    raw_entry_long = (ratio_ab > disp_ratio) & (ret_rel < 0)

    # Caso simétrico: sp500 sobreagitado pero rezagado en precio frente a ndx ->
    # se espera reversión al alza de sp500 vs ndx -> corto el spread
    # (vender ndx, comprar sp500).
    raw_entry_short = (ratio_ba > disp_ratio) & (ret_rel > 0)

    # --- Salidas ---
    # Spread caro: el retorno relativo vuelve a >=0 (largo) o <=0 (corto),
    # o la asimetría de dispersión se disuelve (ratio_ab / ratio_ba < exit_ratio).
    raw_exit_ratio_long = ratio_ab < exit_ratio
    raw_exit_ratio_short = ratio_ba < exit_ratio
    raw_exit_ret_long = ret_rel >= 0
    raw_exit_ret_short = ret_rel <= 0

    # Salida por tiempo: hold_max barras después de una entrada (causal, usa
    # únicamente entradas pasadas vía shift positivo).
    time_exit_long = raw_entry_long.shift(hold_max).fillna(False).astype(bool)
    time_exit_short = raw_entry_short.shift(hold_max).fillna(False).astype(bool)

    raw_exit_long = raw_exit_ret_long | raw_exit_ratio_long | time_exit_long
    raw_exit_short = raw_exit_ret_short | raw_exit_ratio_short | time_exit_short

    # --- Exclusividad estricta entre las cuatro series (prioridad secuencial) ---
    entradas_largo = raw_entry_long.fillna(False).astype(bool)
    entradas_corto = (raw_entry_short & ~entradas_largo).fillna(False).astype(bool)
    salidas_largo = (raw_exit_long & ~entradas_largo & ~entradas_corto).fillna(False).astype(bool)
    salidas_corto = (
        raw_exit_short & ~entradas_largo & ~entradas_corto & ~salidas_largo
    ).fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto