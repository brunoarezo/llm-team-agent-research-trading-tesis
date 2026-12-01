"""Modelo de costes por instrumento, en espacio de retornos.

Fuente: decisions/0005 (el universo exige costes por instrumento) y
decisions/0004 (no se importan los spreads medidos del repo preview: son datos
privados de un broker y la tesis debe ser replicable por terceros).

POR QUÉ NO UN PORCENTAJE PLANO
    El diseño original usaba `fees: 0.001` (10 bps) para todo. Sobre este
    universo eso es incorrecto en un orden de magnitud: el coste de ida y
    vuelta de EURUSD ronda 1 bp y el de la plata ronda 16. Un coste plano
    haría inviables las estrategias de FX y regalaría edge en metales.

POR QUÉ EN BPS Y NO EN TICKS
    `tick_size` / `tick_value` / `contract_size` son aritmética de lotes de
    MetaTrader. Un portfolio de VectorBT dimensionado por porcentaje razona en
    retornos, así que el coste se expresa como fracción del valor de la orden.

QUÉ SIGNIFICAN LOS CAMPOS
    `spread_bps`     media horquilla, en puntos básicos del precio, por lado.
    `commission_bps` comisión por lado, en bps del nocional.
    El coste por lado es la suma; el de ida y vuelta, el doble.

ESTADO DE LOS VALORES — LEER ANTES DE PUBLICAR
    Son estimaciones de mercado minorista típicas (cuentas de spread crudo con
    comisión en FX y metales, CFD sin comisión en índices y energía, horquilla
    del CFD en crypto y comisión por acción en acciones). **Están pendientes de
    verificación contra una fuente pública citable** antes de la corrida
    definitiva, y por eso cada entrada lleva `source` y `asof`.

    Lo que acota el riesgo de que estén algo mal es el gate 2 de
    decisions/0006: toda estrategia se re-evalúa con costes al 1,5x y al 2x, y
    la que solo sobrevive con el coste nominal se descarta. Un error de
    estimación dentro de ese margen no cambia qué estrategias se aprueban.
"""

from dataclasses import dataclass
import functools

# Procedencia común mientras no se cierre la verificación.
_PENDING = "estimación minorista típica — pendiente de fuente pública citable"
_ASOF = "2026-08"
_ASOF_AMPLIACION = "2026-09"


@dataclass(frozen=True)
class Cost:
    spread_bps: float  # media horquilla por lado
    commission_bps: float  # comisión por lado
    source: str
    asof: str

    @property
    def per_side_bps(self) -> float:
        return self.spread_bps + self.commission_bps

    @property
    def round_trip_bps(self) -> float:
        return 2 * self.per_side_bps

    @property
    def fees(self) -> float:
        """Coste por lado como fracción, que es lo que consume VectorBT."""
        return self.per_side_bps / 10_000


def _c(spread_bps: float, commission_bps: float = 0.0, asof: str = _ASOF) -> Cost:
    return Cost(spread_bps, commission_bps, _PENDING, asof)


# FX: horquilla muy estrecha, la comisión domina el coste.
# Referencia usada: ~3,5 USD por lado y lote estándar de 100.000 = 0,35 bps.
_FX_COMMISSION = 0.35

# Helper para los 16 nuevos símbolos con asof 2026-09
_n = functools.partial(_c, asof=_ASOF_AMPLIACION)

COSTS: dict[str, Cost] = {
    # FX majors
    "eurusd": _c(0.10, _FX_COMMISSION),
    "gbpusd": _c(0.15, _FX_COMMISSION),
    "usdjpy": _c(0.12, _FX_COMMISSION),
    "usdchf": _c(0.20, _FX_COMMISSION),
    "usdcad": _c(0.20, _FX_COMMISSION),
    "audusd": _c(0.18, _FX_COMMISSION),
    "nzdusd": _c(0.30, _FX_COMMISSION),
    # FX crosses — horquilla más ancha que los majors
    "eurjpy": _c(0.25, _FX_COMMISSION),
    "gbpjpy": _c(0.45, _FX_COMMISSION),
    "audjpy": _c(0.40, _FX_COMMISSION),
    "eurgbp": _c(0.30, _FX_COMMISSION),
    # Índices (CFD, sin comisión, coste íntegro en la horquilla)
    "sp500": _c(0.50),
    "ndx": _c(0.50),
    "mes": _c(0.50),
    "gdaxi": _c(0.45),
    "ni225": _c(0.60),
    # Metales — la plata es notablemente más cara que el oro
    "xauusd": _c(0.40, 0.35),
    "xagusd": _c(4.00, 0.35),
    # Energía
    "xbrusd": _c(2.00),
    "xtiusd": _c(2.00),
    # Acciones (CFD sobre acciones de EE. UU.): horquilla de céntimos sobre
    # precios de 100-400 USD y comisión por acción, ambas del orden de 1 bp
    # por lado (decisions/0131). La ampliación usa asof 2026-09.
    "aapl": _n(1.0, 1.0),
    "msft": _n(1.0, 1.0),
    "amzn": _n(1.0, 1.0),
    "jpm": _n(1.0, 1.0),
    "nvda": _n(1.0, 1.0),
    "tsla": _n(1.5, 1.0),
    "qqq": _n(0.6, 0.6),
    # Crypto (CFD del bróker): sin comisión, todo el coste está en la horquilla,
    # que crece a medida que baja la liquidez.
    "btcusd": _n(3.0),
    "ethusd": _n(5.0),
    "ltcusd": _n(8.0),
    "solusd": _n(8.0),
    "xrpusd": _n(10.0),
    "bnbusd": _n(10.0),
    "adausd": _n(12.0),
    # Índices adicionales.
    "us30": _n(0.60),
    "uk100": _n(0.80),
}


def cost_for(symbol: str) -> Cost:
    key = symbol.lower().replace("/", "")
    if key not in COSTS:
        raise KeyError(
            f"Sin modelo de coste para {symbol!r}. Añadirlo a COSTS antes de "
            f"backtestearlo: un coste ausente se leería como coste cero."
        )
    return COSTS[key]


# Multiplicadores del gate 2 (decisions/0006): una estrategia cuyo edge no
# sobrevive a costes al doble no se aprueba.
COST_STRESS_MULTIPLIERS = (1.0, 1.5, 2.0)
