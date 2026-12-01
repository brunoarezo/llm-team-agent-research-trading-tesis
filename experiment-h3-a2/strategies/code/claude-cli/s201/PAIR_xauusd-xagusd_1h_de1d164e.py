import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Reversion del spread XAUUSD-XAGUSD en 1h por z-score del residuo (ancla de
# media larga) con filtro de expansion de tics asimetrica.
#
# df_a = XAUUSD (oro), df_b = XAGUSD (plata)
#
# Logica:
#   ratio = log(oro) - log(plata)
#   z     = (ratio - media_larga(ratio)) / desviacion_larga(ratio)
#
#   La media/desviacion se calculan sobre una ventana LARGA (ma_long, del
#   orden de varios meses en barras de 1h) para que el ancla no sea la propia
#   tendencia reciente de la ratio, que es no estacionaria en el corto plazo.
#
#   Ademas se exige que la dislocacion sea de origen microestructural: un
#   repunte de actividad (volumen de tics) en la pata de la plata frente a
#   su propia media reciente, y superior al repunte simultaneo del oro. Si
#   el repunte esta en el oro o no hay repunte asimetrico, no se opera aunque
#   el z-score este extendido.
#
#   Entrada largo spread (largo oro / corto plata): z < -z_in y repunte de
#   actividad en la plata.
#   Entrada corto spread (corto oro / largo plata):  z > +z_in y repunte de
#   actividad en la plata.
#   Salida: |z| < z_out, o transcurrido un numero fijo de barras en posicion
#   (limite de tenencia ligado al timeframe, no es un parametro libre porque
#   ya se dispone del maximo de 5 parametros con impacto directo en las
#   señales).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ma_long": (300, 1800, "int"),      # ventana larga de la ratio (varios meses en 1h)
    "z_in": (1.2, 3.2, "float"),        # umbral de entrada del z-score
    "z_out": (0.0, 1.5, "float"),       # umbral de salida del z-score
    "act_n": (10, 80, "int"),           # ventana de referencia de actividad de tics
    "act_mult": (1.2, 3.5, "float"),    # multiplo de actividad que define un "pico"
}

# Limite de barras en posicion antes de forzar el cierre por tiempo. Es una
# constante de diseño ligada al timeframe (1h): unas pocas jornadas, no un
# parametro libre (ya se usan los 5 parametros permitidos, cada uno con
# impacto directo y verificable en las señales).
_HOLD_MAX_BARS = 90


def indicators(df_a, df_b, ma_long, z_in, z_out, act_n, act_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    mean_long = ratio.rolling(ma_long, min_periods=ma_long).mean()
    std_long = ratio.rolling(ma_long, min_periods=ma_long).std(ddof=0)
    z = (ratio - mean_long) / std_long

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    # Media de actividad de cada pata calculada SOLO con barras pasadas
    # (shift(1) antes del rolling) para que el repunte de la barra actual se
    # compare contra un promedio que no la incluye a si misma.
    act_mean_a = vol_a.shift(1).rolling(act_n, min_periods=act_n).mean()
    act_mean_b = vol_b.shift(1).rolling(act_n, min_periods=act_n).mean()

    act_ratio_a = vol_a / act_mean_a
    act_ratio_b = vol_b / act_mean_b

    spike_silver = (act_ratio_b > act_mult) & (act_ratio_b > act_ratio_a)
    spike_gold = (act_ratio_a > act_mult) & (act_ratio_a > act_ratio_b)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["mean_long"] = mean_long
    out["std_long"] = std_long
    out["z"] = z
    out["act_ratio_a"] = act_ratio_a
    out["act_ratio_b"] = act_ratio_b
    out["spike_silver"] = spike_silver
    out["spike_gold"] = spike_gold
    return out


def generate_signals(df_a, df_b, ma_long, z_in, z_out, act_n, act_mult):
    ind = indicators(df_a, df_b, ma_long, z_in, z_out, act_n, act_mult)

    z = ind["z"]
    spike_silver = ind["spike_silver"]

    valid = z.notna()

    raw_long_entry = (valid & (z < -z_in) & spike_silver).to_numpy()
    raw_short_entry = (valid & (z > z_in) & spike_silver).to_numpy()
    raw_exit_z = (valid & (z.abs() < z_out)).to_numpy()

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if raw_long_entry[i]:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry[i]:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = raw_exit_z[i] or bars_in_pos >= _HOLD_MAX_BARS
            if do_exit:
                if position == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto