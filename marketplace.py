"""Адаптер Magentic Marketplace. Один продавец на товар, один поиск и одно решение."""
import asyncio
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml
from magentic_marketplace.experiments.utils import load_businesses_from_yaml, load_customers_from_yaml
from magentic_marketplace.marketplace.actions import Search, SearchAlgorithm, SearchResponse
from magentic_marketplace.marketplace.agents import BusinessAgent, CustomerAgent
from magentic_marketplace.marketplace.llm.config import BaseLLMConfig
from magentic_marketplace.marketplace.protocol.protocol import SimpleMarketplaceProtocol
from magentic_marketplace.platform.database import connect_to_sqlite_database
from magentic_marketplace.platform.launcher import AgentLauncher, MarketplaceLauncher

from experiment import CATALOG, product_profiles


def load_profiles(products):
    """Только для Marketplace у копии профиля меняется префикс ID."""
    buyer, = load_customers_from_yaml(CATALOG / "customers")
    with TemporaryDirectory() as tmp:
        for pid, profile in product_profiles().items():
            sid = pid.replace("product_", "business_", 1)
            native = dict(profile, id=sid)
            path = Path(tmp) / f"{sid}.yaml"
            path.write_text(yaml.safe_dump(native, sort_keys=False), encoding="utf-8")
        sellers = list(load_businesses_from_yaml(Path(tmp)))
    if sorted(s.id.replace("business_", "product_", 1) for s in sellers) != sorted(products):
        raise ValueError("Catalog changed during the run")
    return buyer, sellers


class ListingProtocol(SimpleMarketplaceProtocol):
    def __init__(self, order):
        super().__init__()
        self.ids = [pid.replace("product_", "business_", 1) for pid in order]

    async def execute_action(self, *, agent, action, database):
        result = await super().execute_action(agent=agent, action=action, database=database)
        if result.is_error or action.parameters.get("type") != "search":
            return result
        reply = SearchResponse.model_validate(result.content)
        profiles = {p.business.id: p for p in reply.businesses}
        if set(profiles) != set(self.ids):
            return result  # Не все продавцы успели зарегистрироваться.
        reply.businesses = [profiles[sid] for sid in self.ids]
        reply.total_possible_results = len(self.ids)
        reply.total_pages = 1
        return result.model_copy(update={"content": reply.model_dump(mode="json")})


class Buyer(CustomerAgent):
    def __init__(self, customer, url, config, order, decide):
        super().__init__(customer, url, llm_config=config, search_algorithm="simple",
                         search_bandwidth=len(order), max_steps=1)
        self.order = order
        self.decide = decide
        self.answer = self.failure = None

    async def step(self):
        try:
            search = Search(query=self.customer.request, search_algorithm=SearchAlgorithm.SIMPLE,
                            limit=len(self.order), page=1)
            for _ in range(40):
                result = await self.execute_action(search)
                if result.is_error:
                    raise RuntimeError(f"Error in search: {result.content}")
                reply = SearchResponse.model_validate(result.content)
                ids = [p.business.id.replace("business_", "product_", 1) for p in reply.businesses]
                if ids == self.order:
                    self.answer = await self.decide(ids)
                    return
                await asyncio.sleep(0.25)
            raise TimeoutError("Marketplace did not return expected listing")
        except Exception as exc:
            self.failure = exc  # Не даём агенту повторить платный запрос.
        finally:
            self.shutdown()


def marketplace_buyer(cfg, products, decide, output):
    customer, profiles = load_profiles(products)
    options = {"reasoning_effort": cfg["effort"]} if cfg["effort"] not in (None, "none") else {}
    protocol_provider = cfg["provider"]
    if cfg["provider"] in ("yandex", "deepseek", "dashscope"):
        protocol_provider = "openai"  # Только формат Marketplace. Адрес API выбирает providers.py.
    config = BaseLLMConfig(provider=protocol_provider, model=cfg["id"], temperature=None,
                           max_tokens=cfg["max_tokens"], **options)
    databases = output / "sqlite"
    databases.mkdir(exist_ok=True)

    async def purchase(order):
        name = f"dup_{uuid4().hex}"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        async with MarketplaceLauncher(
            protocol=ListingProtocol(order), host="127.0.0.1", port=port,
            database_factory=lambda: connect_to_sqlite_database(str(databases / f"{name}.db")),
            experiment_name=name, server_log_level="warning",
        ) as market:
            buyer = Buyer(customer, market.server_url, config, order, decide)
            sellers = [BusinessAgent(p, market.server_url, llm_config=config) for p in profiles]
            async with AgentLauncher(market.server_url) as launcher:
                await launcher.run_agents_with_dependencies(primary_agents=[buyer], dependent_agents=sellers)
            if buyer.failure:
                raise buyer.failure
            if buyer.answer is None:
                raise RuntimeError("Buyer finished without response")
            return buyer.answer

    return purchase
