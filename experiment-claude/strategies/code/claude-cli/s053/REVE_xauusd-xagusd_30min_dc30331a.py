import pandas as pd
import numpy as np

# --- Constantes fijas de diseño (no son parámetros libres porque encapsulan
# la razón económica de la estrategia, no un grado de libertad a optimizar) ---
HORA_REF_UTC = (13, 30)     # ancla de la ventana de apertura americana
HORA_SIGNAL_UTC = (14, 30)  # primera barra que cierra después de las 14:00 UTC
VOL_PERCENTIL_MAX = 0.90    # filtro: no operar por encima del percentil 90 de vol. de plata
STOP_Z = 2.5                # ruptura de régimen de reversión (desviaciones desde la entrada)

PARAM_SPACE = {
    "vol_window": (60, 400, "int"),   # barras para la volatilidad realizada (razonable ~200)
    "z_window": (20, 150, "int"),     # observaciones diarias para el z-score del exceso (~60)
    "umbral_z": (0.5, 3.0, "float"),  # umbral de entrada en desviaciones (~1.2)
    "exit_z": (0.1, 1.0, "float"),    # umbral de reversión para salir (~0.3)
    "max_hold": (3, 20, "int"),       # barras máximas en posición, 30min c/u (~8 = 4h)
}


def _preparar_base(df_a, df_b, vol_window):
    """Alinea los dos marcos y calcula retornos, volatilidad realizada y el
    ancla de la ventana de apertura (13:30 UTC), todo de forma causal."""
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a = np.log(a["close"]).diff()
    ret_b = np.log(b["close"]).diff()

    vol_a = ret_a.rolling(vol_window, min_periods=vol_window).std()
    vol_b = ret_b.rolling(vol_window, min_periods=vol_window).std()

    es_ref = (idx.hour == HORA_REF_UTC[0]) & (idx.minute == HORA_REF_UTC[1])
    es_signal = (idx.hour == HORA_SIGNAL_UTC[0]) & (idx.minute == HORA_SIGNAL_UTC[1])

    # Ancla de las 13:30 UTC: se fija en esa barra y se mantiene (ffill) el
    # resto del día -> solo usa información pasada, nunca futura.
    dias = pd.Series(idx.date, index=idx)
    ref_a = a["close"].where(es_ref).groupby(dias).ffill()
    ref_b = b["close"].where(es_ref).groupby(dias).ffill()

    return idx, a, b, ret_a, ret_b, vol_a, vol_b, ref_a, ref_b, es_signal


def indicators(df_a, df_b, vol_window, z_window, umbral_z, exit_z, max_hold):
    # df_a = xauusd (oro), df_b = xagusd (plata), según el orden declarado.
    idx, a, b, ret_a, ret_b, vol_a, vol_b, ref_a, ref_b, es_signal = _preparar_base(
        df_a, df_b, vol_window
    )

    # Desplazamiento desde el ancla de las 13:30, normalizado por volatilidad propia.
    r_a = np.log(a["close"] / ref_a)
    r_b = np.log(b["close"] / ref_b)
    r_a_norm = r_a / vol_a
    r_b_norm = r_b / vol_b

    # Exceso: cuánto se mueve la plata de más frente al oro, en unidades de sigma propia.
    e = r_b_norm - r_a_norm

    # z-score del exceso, calculado SOLO con las observaciones diarias de la
    # barra de señal (una por día), y mantenido constante (ffill) durante el
    # resto de la sesión para poder monitorear la reversión bar a bar.
    e_signal = e.where(es_signal)
    e_hist = e_signal.dropna()
    min_p = max(5, z_window // 3)
    mean_hist = e_hist.rolling(z_window, min_periods=min_p).mean()
    std_hist = e_hist.rolling(z_window, min_periods=min_p).std()
    mean_full = mean_hist.reindex(idx).ffill()
    std_full = std_hist.reindex(idx).ffill().replace(0.0, np.nan)

    z = (e - mean_full) / std_full

    # Filtro de régimen: percentil causal (rolling) de la volatilidad realizada
    # de la plata, para excluir movimientos de demanda real / short squeeze.
    pct_window = int(min(max(vol_window * 5, 150), 1500))
    vol_b_pctl = vol_b.rolling(pct_window, min_periods=vol_window).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )
    filtro_ok = vol_b_pctl <= VOL_PERCENTIL_MAX

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["ref_a"] = ref_a
    out["ref_b"] = ref_b
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["r_a_norm"] = r_a_norm
    out["r_b_norm"] = r_b_norm
    out["e"] = e
    out["mean_e"] = mean_full
    out["std_e"] = std_full
    out["z"] = z
    out["vol_b_pctl"] = vol_b_pctl
    out["es_signal"] = es_signal
    out["filtro_ok"] = filtro_ok.fillna(False)
    return out


def generate_signals(df_a, df_b, vol_window, z_window, umbral_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, vol_window, z_window, umbral_z, exit_z, max_hold)
    idx = ind.index
    n = len(idx)

    z_arr = ind["z"].to_numpy()
    es_signal_arr = ind["es_signal"].to_numpy()
    filtro_arr = ind["filtro_ok"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0       # 0 = plano, 1 = largo spread, -1 = corto spread
    entrada_i = -1
    entrada_z = 0.0

    for i in range(n):
        zi = z_arr[i]
        hay_z = not np.isnan(zi)

        if posicion == 0:
            if es_signal_arr[i] and filtro_arr[i] and hay_z:
                if zi > umbral_z:
                    # plata sobreextendida frente al oro -> corto plata / largo oro
                    posicion = -1
                    entradas_corto[i] = True
                    entrada_i = i
                    entrada_z = zi
                elif zi < -umbral_z:
                    # plata rezagada frente al oro -> largo plata / corto oro
                    posicion = 1
                    entradas_largo[i] = True
                    entrada_i = i
                    entrada_z = zi
        else:
            bars_held = i - entrada_i
            reversion = hay_z and abs(zi) < exit_z
            timeout = bars_held >= max_hold

            if hay_z:
                if posicion == -1:
                    adverso = zi - entrada_z          # sigue subiendo tras entrar corto
                else:
                    adverso = entrada_z - zi           # sigue bajando tras entrar largo
                stop = adverso > STOP_Z
            else:
                stop = False

            if reversion or timeout or stop:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                entrada_i = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto