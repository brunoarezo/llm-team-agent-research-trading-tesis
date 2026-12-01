"""Tests del generador de esquema y del pedido estructurado.

El generador es más delicado de lo que parece: mientras `list[str]` se
renderizó como `str`, el modelo devolvía obediente una cadena donde el esquema
exigía una lista, y la validación rechazaba la respuesta. Ese único fallo se
llevaba la mitad del gasto del Researcher, y parecía culpa del modelo.
"""

from typing import Literal

import pytest
from pydantic import BaseModel, Field

from team_agent.llm.structured import ask_structured, extract_json, schema_hint


class Anidado(BaseModel):
    nombre: str
    etiquetas: list[str]


class Ejemplo(BaseModel):
    texto: str = Field(description="una descripción")
    nivel: Literal["HIGH", "LOW"]
    lista_de_textos: list[str]
    opcional: float | None = None
    hijos: list[Anidado] = Field(default_factory=list)
    mapa: dict = Field(default_factory=dict)


class LLMFalso:
    def __init__(self, *respuestas: str):
        self.respuestas = list(respuestas)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.respuestas[min(len(self.prompts) - 1, len(self.respuestas) - 1)]


class TestGeneradorDeEsquema:
    def test_una_lista_de_textos_no_se_describe_como_texto(self):
        """El bug que costaba la mitad del gasto del Researcher."""
        hint = schema_hint(Ejemplo)
        assert '"lista_de_textos": [str, ...]' in hint

    def test_enumera_los_valores_de_un_literal(self):
        assert "'HIGH' | 'LOW'" in schema_hint(Ejemplo)

    def test_marca_los_opcionales_como_anulables(self):
        assert "float | null" in schema_hint(Ejemplo)

    def test_expande_los_modelos_anidados(self):
        hint = schema_hint(Ejemplo)
        assert '"nombre"' in hint and '"etiquetas"' in hint

    def test_incluye_las_descripciones_de_los_campos(self):
        assert "una descripción" in schema_hint(Ejemplo)

    def test_los_diccionarios_se_describen_como_tales(self):
        assert '"mapa": dict' in schema_hint(Ejemplo)

    def test_se_construye_desde_el_modelo_y_no_puede_desincronizarse(self):
        """Todo campo declarado aparece en la descripción."""
        hint = schema_hint(Ejemplo)
        for campo in Ejemplo.model_fields:
            assert f'"{campo}"' in hint


class TestExtraccion:
    def test_saca_el_json_de_un_bloque_markdown(self):
        assert extract_json('bla\n```json\n{"a": 1}\n```\nbla') == '{"a": 1}'

    def test_saca_el_objeto_sin_bloque(self):
        assert extract_json('texto {"a": 1} más texto') == '{"a": 1}'

    def test_devuelve_la_respuesta_si_no_hay_objeto(self):
        assert extract_json("nada de json") == "nada de json"


class TestPedidoEstructurado:
    VALIDO = '{"texto":"x","nivel":"HIGH","lista_de_textos":["a"],"opcional":null,"hijos":[],"mapa":{}}'

    def test_parsea_una_respuesta_valida(self):
        r = ask_structured(LLMFalso(self.VALIDO), "haz algo", Ejemplo)
        assert r.ok and r.format_failures == 0
        assert r.value.nivel == "HIGH"

    def test_reintenta_e_informa_del_error_concreto(self):
        malo = self.VALIDO.replace('"HIGH"', '"altisimo"')
        llm = LLMFalso(malo, self.VALIDO)
        r = ask_structured(llm, "haz algo", Ejemplo)
        assert r.ok and r.format_failures == 1
        assert "El intento anterior falló" in llm.prompts[1]
        assert "nivel" in llm.prompts[1]

    def test_se_rinde_y_devuelve_los_problemas(self):
        r = ask_structured(LLMFalso("no es json"), "haz algo", Ejemplo)
        assert not r.ok
        assert r.problems

    def test_el_esquema_viaja_en_el_prompt(self):
        llm = LLMFalso(self.VALIDO)
        ask_structured(llm, "haz algo", Ejemplo)
        assert "[str, ...]" in llm.prompts[0]


class TestLaPlantillaDiceLosTopes:
    """`_render` mostraba tipo y descripción, y un `max_length` quedaba
    invisible hasta que la validación lo rechazaba.

    Le pasó al rol de aprendizaje: escribió tres veces reglas de ~390
    caracteres contra un tope de 300 y agotó los reintentos (decisions/0060).
    """

    def test_muestra_el_maximo_de_caracteres(self):
        class M(BaseModel):
            texto: str = Field(max_length=300, description="la regla")

        hint = schema_hint(M)
        assert "máx 300 caracteres" in hint
        assert "la regla" in hint, "la descripción no se pierde"

    def test_muestra_el_tope_de_una_lista(self):
        class M(BaseModel):
            cosas: list[str] = Field(max_length=40)

        assert "máx 40" in schema_hint(M)

    def test_muestra_los_limites_numericos(self):
        class M(BaseModel):
            n: int = Field(ge=0, le=1)

        hint = schema_hint(M)
        assert ">= 0" in hint and "<= 1" in hint

    def test_un_campo_sin_restricciones_no_cambia(self):
        class M(BaseModel):
            libre: str

        assert schema_hint(M).count("#") == 0
