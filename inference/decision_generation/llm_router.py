from __future__ import annotations

import logging

from ..common import LLMClient

from .config import DecisionGenConfig, ROLE_NAMES, SamplingConfig

logger = logging.getLogger(__name__)


class ClientRouter:
    ROLES = ROLE_NAMES

    def __init__(
        self,
        client: LLMClient,
        samplings: dict[str, SamplingConfig],
    ):
        self._client = client
        self._samplings = samplings
        logger.info(
            "ClientRouter: shared endpoint %s (model=%s, req_cap=%d) "
            "for %d role(s)",
            client.base_url, client.model_name, client.max_concurrent,
            len(self.ROLES),
        )

    def get(self, role: str) -> LLMClient:
        return self._client

    def get_sampling(self, role: str) -> SamplingConfig:
        return self._samplings.get(role, SamplingConfig())

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self._client.close()


def build_router(config: DecisionGenConfig) -> ClientRouter:
    if not config.server_url:
        raise ValueError("--server_url is required")
    if not config.model_name:
        raise ValueError("--model_name is required")
    client = LLMClient(
        api_key=config.api_key,
        base_url=config.server_url,
        model_name=config.model_name,
        max_concurrent=config.max_concurrent_requests,
        max_retries=config.max_retries,
        retry_base_delay=config.retry_base_delay,
        request_timeout=config.request_timeout,
    )
    return ClientRouter(client, config.get_samplings())
