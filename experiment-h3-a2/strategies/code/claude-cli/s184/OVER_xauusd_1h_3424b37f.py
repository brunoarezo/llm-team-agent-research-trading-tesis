import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ultimas_n": (3, 15, "int"),
    "umbral_caida": (0.3, 3.0, "float"),
    "ma_n": (50, 300, "int"),
    "hora_cierre": (18, 23, "int"),
    "hora_salida": (4, 9, "int"),
}


def indicators(df, ultimas_n, umbral_caida, ma_n, hora_cierre, hora_salida):
    close = df["close"]

    # Retorno acumulado del tramo americano: compara el cierre actual con el
    # cierre de ultimas_n barras atras (causal, sin mirar al futuro).
    retorno_sesion = close / close.shift(ultimas_n) - 1.0

    # Media movil larga para el filtro de tendencia estructural.
    ma_larga = close.rolling(ma_n, min_periods=ma_n).mean()

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "retorno_sesion": retorno_sesion,
            "ma_larga": ma_larga,
            "hora": hora,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ultimas_n, umbral_caida, ma_n, hora_cierre, hora_salida):
    ind = indicators(df, ultimas_n, umbral_caida, ma_n, hora_cierre, hora_salida)
    close = df["close"]
    hora = ind["hora"]
    umbral = umbral_caida / 100.0

    # Venta forzosa de cierre: caida del tramo americano mas alla del umbral.
    caida_forzada = ind["retorno_sesion"] < -umbral

    # No comprar caidas dentro de un mercado bajista estructural.
    tendencia_alcista = close > ind["ma_larga"]

    entries = (hora == hora_cierre) & caida_forzada & tendencia_alcista
    entries = entries.fillna(False)

    # Salida en la reapertura europea.
    exit_hora = hora == hora_salida

    # Fallback temporal si el sello de hora_salida no aparece (huecos de
    # calendario, fin de semana, festivos): cierra tras un numero fijo de
    # barras desde la ultima entrada. Calculo puramente causal (ffill solo
    # propaga hacia adelante informacion ya conocida).
    max_barras = 24
    n = len(df)
    bar_idx = np.arange(n)
    entry_positions = pd.Series(
        np.where(entries.values, bar_idx, np.nan), index=df.index
    )
    last_entry_idx = entry_positions.ffill()
    bars_since_entry = bar_idx - last_entry_idx.values
    exit_timeout = pd.Series(bars_since_entry >= max_barras, index=df.index) & last_entry_idx.notna()

    exits = (exit_hora | exit_timeout).fillna(False)

    return entries, exits