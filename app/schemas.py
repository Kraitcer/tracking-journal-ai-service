"""Схемы проверки запросов, структурированных AI-ответов и источников данных."""

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

EntityType = Literal["project", "goal", "task", "subTask"]
AIHereModel = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^\S+$")]


class ChatModel(BaseModel):
    """Модель и цены за миллион токенов, предоставленные AIhere."""

    id: str
    name: str
    family: str
    context_tokens: int
    price_input_per_1m: float
    price_output_per_1m: float


class ModelCatalog(BaseModel):
    """Каталог моделей и признак использования устаревшего кэша."""

    models: list[ChatModel]
    stale: bool


class AiHereImagePrice(BaseModel):
    label: str = Field(min_length=1)
    name: str = Field(min_length=1)
    subtitle: str = ""
    group: str = ""
    final: Decimal = Field(ge=0, allow_inf_nan=False)


class AiHereImageCatalog(BaseModel):
    generated_at: str = Field(min_length=1)
    prices: list[AiHereImagePrice] = Field(min_length=1)


class AiHereBalance(BaseModel):
    """Актуальный баланс аккаунта AIhere."""

    amount: float
    currency: str = "RUB"
    synced_at: str


class AiHereUsageDay(BaseModel):
    """Расходы AIhere за день, а не отдельная транзакция."""

    date: date
    spent: float = Field(ge=0, allow_inf_nan=False)
    requests: int = Field(ge=0)
    failed: int = Field(ge=0)


class AiHereUsageModel(BaseModel):
    model: str
    kind: str
    spent: float = Field(ge=0, allow_inf_nan=False)
    requests: int = Field(ge=0)
    failed: int = Field(ge=0)


class AiHereUsage(BaseModel):
    date_from: date
    date_to: date
    total_spent: float = Field(ge=0, allow_inf_nan=False)
    days: list[AiHereUsageDay]
    models: list[AiHereUsageModel]
    synced_at: str

    @model_validator(mode="after")
    def validate_period(self) -> "AiHereUsage":
        if self.date_from > self.date_to:
            raise ValueError("date_from must not be after date_to")
        return self


class UserRecord(BaseModel):
    """Запись проекта, цели, задачи или подзадачи для передачи модели как контекста."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=100)
    entity_type: EntityType
    entity_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=12000)


class AnswerRequest(BaseModel):
    """Запрос ответа на вопрос с необязательным веб-поиском и записями пользователя."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    model: AIHereModel | None = None
    web_search: bool = False
    include_images: bool = False
    records: list[UserRecord] = Field(default_factory=list, max_length=40)

    @model_validator(mode="after")
    def require_web_search_for_images(self) -> "AnswerRequest":
        """Отклоняет запрос изображений без включённого веб-поиска."""
        if self.include_images and not self.web_search:
            raise ValueError("include_images requires web_search=true.")
        return self


class EditRequest(BaseModel):
    """Запрос переписывания или продолжения текста с инструкцией и контекстом."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["rewrite", "continue"]
    model: AIHereModel | None = None
    text: str = Field(min_length=1, max_length=12000)
    instruction: str | None = Field(default=None, max_length=2000)
    context: str | None = Field(default=None, max_length=6000)


class SourceReference(BaseModel):
    """Ссылка на источник по его идентификатору, без дублирования данных источника."""

    source_id: str = Field(min_length=1, max_length=100)


class ParagraphBlock(BaseModel):
    """Абзац AI-ответа с текстом и идентификаторами подтверждающих источников."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["paragraph"]
    text: str = Field(min_length=1, max_length=8000)
    citations: list[str] = Field(default_factory=list, max_length=10)


class HeadingBlock(BaseModel):
    """Заголовок AI-ответа первого, второго или третьего уровня со ссылками на источники."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["heading"]
    level: Literal[1, 2, 3]
    text: str = Field(min_length=1, max_length=500)
    citations: list[str] = Field(default_factory=list, max_length=10)


class ListBlock(BaseModel):
    """Маркированный или нумерованный список AI-ответа со ссылками на источники."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["list"]
    ordered: bool = False
    items: list[str] = Field(min_length=1, max_length=50)
    citations: list[str] = Field(default_factory=list, max_length=10)


class TableBlock(BaseModel):
    """Таблица AI-ответа с заголовками столбцов, строками и ссылками на источники."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["table"]
    columns: list[str] = Field(min_length=1, max_length=12)
    rows: list[list[str]] = Field(min_length=1, max_length=50)
    citations: list[str] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def validate_row_widths(self) -> "TableBlock":
        """Проверяет, что число ячеек каждой строки совпадает с числом столбцов."""
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("Every table row must match the number of columns.")
        return self


class ImageBlock(BaseModel):
    """Изображение в ответе с HTTP(S)-адресом, описанием и идентификатором источника."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["image"]
    url: HttpUrl
    alt_text: str = Field(default="", max_length=1000)
    source_id: str = Field(min_length=1, max_length=100)


AnswerBlock = Annotated[
    ParagraphBlock | HeadingBlock | ListBlock | TableBlock | ImageBlock,
    Field(discriminator="type"),
]


class Source(BaseModel):
    """Данные веб-источника или локальной записи, на которые ссылаются блоки ответа."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    kind: Literal["web", "local"]
    title: str
    url: HttpUrl | None = None
    snippet: str = ""
    record_id: str | None = None


class AnswerContent(BaseModel):
    """Структурированное содержимое ответа модели для проверки перед выдачей клиенту."""

    model_config = ConfigDict(extra="forbid")

    blocks: list[AnswerBlock] = Field(min_length=1, max_length=100)


class AnswerResponse(BaseModel):
    """Ответ API с блоками, источниками, предупреждениями и сведениями о генерации.

    Содержит идентификатор запроса, имя модели и доступную статистику токенов.
    """

    request_id: str
    blocks: list[AnswerBlock]
    sources: list[Source]
    warnings: list[str] = Field(default_factory=list)
    model: str
    usage: dict[str, int] | None = None


class EditResponse(BaseModel):
    """Результат правки с предложенным текстом без изменения исходной записи.

    Содержит идентификатор запроса, действие, имя модели и статистику токенов,
    если она доступна.
    """

    request_id: str
    action: Literal["rewrite", "continue"]
    suggested_text: str
    model: str
    usage: dict[str, int] | None = None
