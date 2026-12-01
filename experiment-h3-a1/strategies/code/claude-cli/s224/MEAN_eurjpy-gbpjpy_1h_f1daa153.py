import pandas as pd
import numpy as np

# --- Constantes internas (no son parámetros libres: no escalan tamaño, solo
# fijan reglas de régimen/tiempo que no necesitan ser buscadas en la
# optimización porque ya dependen de los parámetros libres declarados) ---
VOL_MULT = 2.5          # tolerancia de volatilidad del spread vs su mediana de 500 barras
VOL_MEDIANA_N = 500     # ventana de la mediana de volatilidad de referencia
MAX_BARS_FACTOR = 3.0   # tiempo máximo en el trade, como múltiplo de ventana_media

PARAM_SPACE = {
    "ventana_media": (20, 200, "int"),
    "ventana_std": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana_media, ventana_std, z_entrada, z_salida, z_stop):
    """
    df_a = eurjpy, df_b = gbpjpy. Devuelve el log-spread y todos los
    estadísticos continuos usados por generate_signals, calculados solo
    con información hasta la barra actual (rolling hacia atrás, sin center,
    sin shift negativo, sin estadísticos sobre la serie completa).
    """
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])

    media = log_spread.rolling(window=ventana_media, min_periods=ventana_media).mean()
    std = log_spread.rolling(window=ventana_std, min_periods=ventana_std).std()
    zscore = (log_spread - media) / std

    # Mediana de volatilidad de referencia (régimen), causal: solo pasado.
    std_mediana = std.rolling(window=VOL_MEDIANA_N, min_periods=50).median()
    regimen_ok = std <= (VOL_MULT * std_mediana)
    regimen_ok = regimen_ok.fillna(False)

    # Filtro de sesión: barras con un salto de tiempo anómalo (hueco de
    # fin de semana / festivo) y la primera barra del lunes, usando solo
    # el timestamp de la barra actual y el de la anterior (backward-looking).
    idx = df_a.index
    dt_sec = pd.Series(idx, index=idx).diff().dt.total_seconds()
    dt_sec = dt_sec.fillna(dt_sec.median() if dt_sec.notna().any() else 3600.0)
    weekday = pd.Series(idx.dayofweek, index=idx)
    gap_bar = dt_sec > (1.5 * 3600.0)
    lunes_apertura = (weekday == 0) & (weekday.shift(1).fillna(-1) != 0)
    session_block = (gap_bar | lunes_apertura).fillna(False)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media": media,
            "std": std,
            "zscore": zscore,
            "std_mediana": std_mediana,
            "regimen_ok": regimen_ok,
            "session_block": session_block,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_media, ventana_std, z_entrada, z_salida, z_stop):
    """
    Señales sobre el SPREAD eurjpy - gbpjpy (largo = comprar eurjpy / vender
    gbpjpy). Gestión de posición secuencial (solo hacia adelante, causal)
    porque la salida por tiempo (max_bars) y el stop necesitan saber cuánto
    lleva abierta la posición actual, lo que no es un cálculo vectorizable
    sin estado.
    """
    ind = indicators(df_a, df_b, ventana_media, ventana_std, z_entrada, z_salida, z_stop)

    z = ind["zscore"].to_numpy()
    regimen_ok = ind["regimen_ok"].to_numpy()
    session_block = ind["session_block"].to_numpy()

    n = len(z)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    max_bars = max(5, int(round(MAX_BARS_FACTOR * ventana_media)))

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_trade = 0

    for i in range(n):
        zi = z[i]
        valid = np.isfinite(zi)

        if position == 0:
            if valid and regimen_ok[i] and not session_block[i]:
                if zi < -z_entrada:
                    entradas_largo[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zi > z_entrada:
                    entradas_corto[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            if position == 1:
                if valid and zi >= -z_salida:
                    salidas_largo[i] = True
                    position = 0
                elif valid and zi < -z_stop:
                    salidas_largo[i] = True
                    position = 0
                elif bars_in_trade >= max_bars:
                    salidas_largo[i] = True
                    position = 0
            else:  # position == -1
                if valid and zi <= z_salida:
                    salidas_corto[i] = True
                    position = 0
                elif valid and zi > z_stop:
                    salidas_corto[i] = True
                    position = 0
                elif bars_in_trade >= max_bars:
                    salidas_corto[i] = True
                    position = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )