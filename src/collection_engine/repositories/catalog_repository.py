from abc import ABC, abstractmethod

from collection_engine.enums.locale import Locale
from collection_engine.models.product import Product


class CatalogRepository(ABC):
    """Persistence abstraction for the product catalog, decoupling the API
    layer from a specific catalog store (a static in-process list here; a
    product database or catalog service in a production deployment)."""

    @abstractmethod
    def list_products(self) -> list[Product]:
        """Return every catalog product available for retrieval."""


class StaticCatalogRepository(CatalogRepository):
    """Deterministic, offline stand-in for a product catalog database.

    Serves a small fixed multi-category, multi-locale catalog so the API
    layer can be exercised end-to-end without external data dependencies.
    """

    def __init__(self) -> None:
        self._products = [
            Product(
                id="p1",
                title="Trail Running Shoes",
                description="Lightweight shoes with grip soles for uneven terrain.",
                category="footwear",
                locale=Locale.EN_US,
            ),
            Product(
                id="p2",
                title="Insulated Hiking Jacket",
                description="Waterproof jacket rated for cold, wet mountain weather.",
                category="outerwear",
                locale=Locale.EN_US,
            ),
            Product(
                id="p3",
                title="Collapsible Trekking Poles",
                description="Adjustable aluminum poles for stability on steep trails.",
                category="gear",
                locale=Locale.EN_US,
            ),
            Product(
                id="p4",
                title="Wanderschuhe für Berge",
                description="Robuste Schuhe mit Profilsohle für felsiges Gelände.",
                category="footwear",
                locale=Locale.DE_DE,
            ),
            Product(
                id="p5",
                title="Espresso Machine",
                description="Countertop machine with a built-in grinder and milk frother.",
                category="kitchen",
                locale=Locale.EN_US,
            ),
            Product(
                id="p6",
                title="Ceramic Pour-Over Dripper",
                description="Slow-brew coffee dripper for a lighter, cleaner cup.",
                category="kitchen",
                locale=Locale.EN_US,
            ),
            Product(
                id="p7",
                title="Sac à Dos de Randonnée",
                description="Sac léger de 30 litres avec support lombaire pour longues marches.",
                category="gear",
                locale=Locale.FR_FR,
            ),
            Product(
                id="p8",
                title="Wireless Trail Headphones",
                description="Sweat-resistant earbuds with secure hooks for running.",
                category="electronics",
                locale=Locale.EN_US,
            ),
        ]

    def list_products(self) -> list[Product]:
        return list(self._products)
