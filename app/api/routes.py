"""HTTP-маршруты AI-сервиса."""

import hmac
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.api.sse import event_stream
from app.schemas import (
    AiHereBalance,
    AiHereImageCatalog,
    AiHereUsage,
    AnswerRequest,
    AnswerResponse,
    EditRequest,
    EditResponse,
    ModelCatalog,
)
from app.services.service import AIService

service_bearer = HTTPBearer(auto_error=False)


async def require_service_auth(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(service_bearer)
    ],
) -> None:
    provided = (
        credentials.credentials
        if credentials is not None and credentials.scheme.lower() == "bearer"
        else ""
    )
    expected = request.app.state.ai_service_token
    if not provided or not hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail={"code": "service_auth_required", "message": "Valid service token required."},
            headers={"WWW-Authenticate": "Bearer"},
        )


router = APIRouter()


def get_service(request: Request) -> AIService:
    """Возвращает общий экземпляр AI-сервиса для внедрения в обработчики запросов."""
    return request.app.state.ai_service


ServiceDependency = Annotated[AIService, Depends(get_service)]


@router.get("/", tags=["status"])
async def root() -> dict[str, str]:
    """Возвращает название сервиса и адреса документации и схемы OpenAPI."""
    return {
        "service": "Tracking Journal AI Service",
        "docs": "/docs",
        "openapi": "/openapi.json",
    }


@router.get("/health", tags=["status"])
async def health() -> dict[str, str]:
    """Подтверждает доступность приложения без проверки внешних провайдеров."""
    return {"status": "ok"}


@router.get(
    "/v1/models",
    response_model=ModelCatalog,
    tags=["AI"],
    summary="List AIhere chat models and token prices",
    dependencies=[Depends(require_service_auth)],
)
async def list_models(ai_service: ServiceDependency) -> ModelCatalog:
    """Возвращает каталог AIhere с признаком устаревших данных."""
    return await ai_service.list_models()


@router.get(
    "/v1/provider/aihere/image-prices",
    response_model=AiHereImageCatalog,
    tags=["billing"],
    dependencies=[Depends(require_service_auth)],
)
async def aihere_image_prices(ai_service: ServiceDependency) -> AiHereImageCatalog:
    """Возвращает тарифные позиции AIhere для изображений."""
    return await ai_service.get_aihere_image_prices()


@router.get(
    "/v1/provider/aihere/balance",
    response_model=AiHereBalance,
    tags=["billing"],
    dependencies=[Depends(require_service_auth)],
)
async def aihere_balance(ai_service: ServiceDependency) -> AiHereBalance:
    """Возвращает нормализованный баланс AIhere."""
    return await ai_service.get_aihere_balance()


@router.get(
    "/v1/provider/aihere/usage",
    response_model=AiHereUsage,
    tags=["billing"],
    dependencies=[Depends(require_service_auth)],
)
async def aihere_usage(
    ai_service: ServiceDependency,
) -> AiHereUsage:
    """Возвращает агрегированные расходы AIhere за период."""
    return await ai_service.get_aihere_usage()


@router.post(
    "/v1/answers",
    response_model=AnswerResponse,
    tags=["AI"],
    summary="Answer a question with optional web search and user records",
    dependencies=[Depends(require_service_auth)],
)
async def answer(
    payload: AnswerRequest, ai_service: ServiceDependency
) -> AnswerResponse:
    """Передаёт вопрос AI-сервису и возвращает готовый структурированный ответ."""
    return await ai_service.answer(payload)


@router.post(
    "/v1/edits",
    response_model=EditResponse,
    tags=["AI"],
    summary="Rewrite or continue text without changing the source",
    dependencies=[Depends(require_service_auth)],
)
async def edit(
    payload: EditRequest, ai_service: ServiceDependency
) -> EditResponse:
    """Возвращает предложенную AI-сервисом правку или продолжение исходного текста."""
    return await ai_service.edit(payload)


@router.post(
    "/v1/answers/events",
    response_class=EventSourceResponse,
    tags=["AI"],
    summary="Stream answer processing events (SSE)",
    dependencies=[Depends(require_service_auth)],
)
async def answer_events(
    payload: AnswerRequest, ai_service: ServiceDependency
) -> AsyncIterator[ServerSentEvent]:
    """Передаёт по SSE этапы подготовки ответа и итоговый результат либо ошибку."""
    async for event in event_stream(
        lambda notify: ai_service.answer(payload, notify)
    ):
        yield event


@router.post(
    "/v1/edits/events",
    response_class=EventSourceResponse,
    tags=["AI"],
    summary="Stream edit processing events (SSE)",
    dependencies=[Depends(require_service_auth)],
)
async def edit_events(
    payload: EditRequest, ai_service: ServiceDependency
) -> AsyncIterator[ServerSentEvent]:
    """Передаёт по SSE этапы правки текста и итоговый результат либо ошибку."""
    async for event in event_stream(
        lambda notify: ai_service.edit(payload, notify)
    ):
        yield event

