from fastapi import APIRouter, Depends, HTTPException

from collection_engine.api.dependencies import get_collection_pipeline_service
from collection_engine.models.collection_request import CollectionGenerationRequest
from collection_engine.models.ranked_collection import RankedCollection
from collection_engine.services.collection_pipeline_service import CollectionPipelineService

router = APIRouter(prefix="/collections", tags=["collections"])


@router.post("/generate", response_model=list[RankedCollection])
def generate_collections(
    request: CollectionGenerationRequest,
    pipeline: CollectionPipelineService = Depends(get_collection_pipeline_service),
) -> list[RankedCollection]:
    """Run the retrieval -> generation -> evaluation -> ranking pipeline for
    a shopper query and return candidate collections best-first."""
    try:
        return pipeline.generate_ranked_collections(
            query=request.query,
            locale=request.locale,
            user_context=request.user_context,
            candidate_top_ks=request.candidate_top_ks,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
