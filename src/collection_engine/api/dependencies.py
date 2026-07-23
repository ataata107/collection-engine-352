from functools import lru_cache

from collection_engine.repositories.catalog_repository import (
    CatalogRepository,
    StaticCatalogRepository,
)
from collection_engine.repositories.vector_repository import InMemoryVectorRepository
from collection_engine.services.collection_generator import TemplateCollectionGenerator
from collection_engine.services.collection_judge import TemplateCollectionJudge
from collection_engine.services.embedding_service import TfidfEmbeddingProvider
from collection_engine.services.evaluation_service import EvaluationService
from collection_engine.services.generation_service import GenerationService
from collection_engine.services.personalization_scorer import (
    CategoryAffinityPersonalizationScorer,
)
from collection_engine.services.collection_pipeline_service import CollectionPipelineService
from collection_engine.services.ranking_service import RankingService
from collection_engine.services.retrieval_service import RetrievalService


@lru_cache
def get_catalog_repository() -> CatalogRepository:
    return StaticCatalogRepository()


@lru_cache
def get_retrieval_service() -> RetrievalService:
    """Builds and indexes the retrieval service once per process.

    Swapping in a hosted embedding model or a persistent vector store later
    only requires changing the concrete types constructed here - callers
    depend on RetrievalService, not on TfidfEmbeddingProvider or
    InMemoryVectorRepository directly.
    """
    service = RetrievalService(
        embedding_provider=TfidfEmbeddingProvider(),
        vector_repository=InMemoryVectorRepository(),
    )
    service.index_catalog(get_catalog_repository().list_products())
    return service


@lru_cache
def get_generation_service() -> GenerationService:
    return GenerationService(generator=TemplateCollectionGenerator())


@lru_cache
def get_evaluation_service() -> EvaluationService:
    return EvaluationService(judge=TemplateCollectionJudge())


@lru_cache
def get_ranking_service() -> RankingService:
    return RankingService(personalization_scorer=CategoryAffinityPersonalizationScorer())


@lru_cache
def get_collection_pipeline_service() -> CollectionPipelineService:
    return CollectionPipelineService(
        retrieval_service=get_retrieval_service(),
        generation_service=get_generation_service(),
        evaluation_service=get_evaluation_service(),
        ranking_service=get_ranking_service(),
    )
