from fastapi import FastAPI

from collection_engine.controllers.collection_controller import router as collection_router

app = FastAPI(
    title="Collection Engine",
    description=(
        "Retrieval-augmented generation of themed product collections, "
        "with LLM-as-judge evaluation and personalized ranking."
    ),
)
app.include_router(collection_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
