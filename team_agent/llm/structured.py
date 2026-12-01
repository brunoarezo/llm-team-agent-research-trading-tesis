"""Pide una respuesta JSON a un modelo y la valida contra un esquema Pydantic.

Fuente: decisions/0004 (los cuatro equipos reciben trato idéntico).

POR QUÉ JSON PEDIDO POR PROMPT Y NO SALIDA ESTRUCTURADA NATIVA
    Anthropic, OpenAI y Kimi ofrecen mecanismos propios de salida estructurada,
    y **no son equivalentes**: difieren en cómo se declara el esquema, en si
    garantizan la conformidad y en cuánto reescriben el prompt por dentro.
    Usarlos daría a cada equipo un andamiaje distinto, y la comparación dejaría
    de medir el modelo para medir la calidad de su modo estructurado.

    Pedir JSON en el texto del prompt es lo único idéntico para los tres. El
    coste es tener que reintentar cuando el modelo no cumple — y ese coste, a su
    vez, es un dato: la tasa de fallo de formato por equipo se registra.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from types import UnionType
from typing import Literal, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

from team_agent.llm.client import RespuestaTruncada

from team_agent.agents.coder import LLMClient

T = TypeVar("T", bound=BaseModel)

MAX_FORMAT_RETRIES = 3

_BLOQUE_JSON = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


@dataclass
class StructuredResult:
    """Lo que devolvió el modelo, más cuántas veces falló el formato.

    `format_failures` no es ruido de implementación: es una medida de cuán bien
    cada modelo sigue instrucciones, comparable entre equipos.
    """

    value: BaseModel | None
    format_failures: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.value is not None


def extract_json(response: str) -> str:
    """Saca el JSON del bloque markdown, o del primer objeto que encuentre."""
    match = _BLOQUE_JSON.search(response)
    if match:
        return match.group(1).strip()
    inicio, fin = response.find("{"), response.rfind("}")
    if inicio != -1 and fin > inicio:
        return response[inicio : fin + 1]
    return response.strip()


def _describe(anotacion, sangria: str) -> str:
    """Describe un tipo tal como el modelo debe devolverlo.

    Es más delicado de lo que parece y un error aquí sale caro: mientras
    `list[str]` se renderizó como `str` a secas, el modelo devolvía obediente
    una cadena donde el esquema exigía una lista, y la validación rechazaba la
    respuesta. Ese único fallo se llevaba la mitad del gasto del Researcher en
    reintentos, y parecía culpa del modelo cuando era de esta función.
    """
    if isinstance(anotacion, type) and issubclass(anotacion, BaseModel):
        return _render(anotacion, sangria).lstrip()

    origen = get_origin(anotacion)
    args = get_args(anotacion)

    # Literal: sus argumentos son los VALORES admitidos, no tipos.
    if origen is Literal:
        return " | ".join(repr(a) for a in args)

    # Uniones (incluido `X | None`): se describen las alternativas.
    if origen in (Union, UnionType):
        partes = [_describe(a, sangria) for a in args if a is not type(None)]
        return " | ".join(partes) + (" | null" if type(None) in args else "")

    # Secuencias: se muestra el elemento, expandido si es un modelo.
    if origen in (list, tuple, set, frozenset) and args:
        interior = _describe(args[0], sangria + "  ")
        if "\n" in interior:
            return f"[\n{sangria}  {interior},\n{sangria}  ...\n{sangria}]"
        return f"[{interior}, ...]"

    if origen is dict:
        return "dict"

    return getattr(anotacion, "__name__", str(anotacion))


def _restricciones(campo) -> list[str]:
    """Los topes que Pydantic va a exigir, dichos en la propia plantilla.

    Sin esto el modelo no puede saberlos: `_render` mostraba tipo y
    descripción, y un `max_length` quedaba invisible hasta que la validación
    lo rechazaba. Le pasó al rol de aprendizaje, que escribió tres veces
    reglas de ~390 caracteres contra un tope de 300 y agotó los reintentos
    sin llegar a entender qué le pedían (decisions/0060).
    """
    fuera = []
    for m in getattr(campo, "metadata", ()):  # annotated_types
        if (v := getattr(m, "max_length", None)) is not None:
            fuera.append(f"máx {v} caracteres")
        if (v := getattr(m, "min_length", None)) is not None:
            fuera.append(f"mín {v} caracteres")
        if (v := getattr(m, "ge", None)) is not None:
            fuera.append(f">= {v}")
        if (v := getattr(m, "le", None)) is not None:
            fuera.append(f"<= {v}")
    return fuera


def _render(model: type[BaseModel], sangria: str = "") -> str:
    lineas = []
    for nombre, campo in model.model_fields.items():
        tipo = _describe(campo.annotation, sangria + "  ")
        notas = [n for n in (campo.description, *_restricciones(campo)) if n]
        descripcion = f"  # {', '.join(notas)}" if notas else ""
        lineas.append(f'{sangria}  "{nombre}": {tipo}{descripcion}')
    cuerpo = ",\n".join(lineas)
    return f"{sangria}{{\n{cuerpo}\n{sangria}}}"


def schema_hint(model: type[BaseModel]) -> str:
    """Describe los campos esperados, con sus valores admitidos.

    Se construye desde el propio modelo Pydantic para que no pueda quedar
    desincronizado del esquema que después valida la respuesta.
    """
    return _render(model)


def ask_structured(
    llm: LLMClient,
    prompt: str,
    model: type[T],
    max_retries: int = MAX_FORMAT_RETRIES,
) -> StructuredResult:
    """Pide una respuesta conforme a `model`, reintentando si el formato falla.

    Los reintentos incluyen el error concreto, para que el modelo pueda
    corregirlo en vez de repetirlo.
    """
    instruccion = (
        f"{prompt}\n\n"
        f"Responde ÚNICAMENTE con un objeto JSON con esta forma exacta:\n"
        f"{schema_hint(model)}\n\n"
        f"Sin texto antes ni después. Sin explicaciones."
    )

    problemas: list[str] = []
    for intento in range(max_retries):
        try:
            respuesta = llm.complete(
                instruccion
                if not problemas
                else f"{instruccion}\n\nEl intento anterior falló: {problemas[-1]}\nCorrígelo."
            )
        except RespuestaTruncada as corte:
            # Un JSON cortado falla la validacion por "falta el campo X", que
            # manda al modelo a corregir un campo que si habia escrito. Decirle
            # que se quedo sin sitio es lo unico que puede arreglarlo.
            problemas.append(str(corte))
            continue
        crudo = extract_json(respuesta)

        try:
            return StructuredResult(value=model.model_validate_json(crudo), format_failures=intento)
        except ValidationError as exc:
            problemas.append(_resumir(exc))
        except (json.JSONDecodeError, ValueError):
            problemas.append("la respuesta no es JSON válido")

    return StructuredResult(value=None, format_failures=max_retries, problems=problemas)


def _resumir(exc: ValidationError) -> str:
    """Convierte el error de Pydantic en algo que un modelo pueda corregir."""
    partes = []
    for error in exc.errors()[:5]:
        campo = ".".join(str(p) for p in error["loc"]) or "(raíz)"
        partes.append(f"{campo}: {error['msg']}")
    return "; ".join(partes)
