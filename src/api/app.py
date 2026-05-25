try:
    from fastapi import FastAPI

    app = FastAPI(title="AI Character Celebrity Similarity Risk Scanner")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

except Exception:
    app = None

    def health() -> dict[str, str]:
        return {"status": "ok"}

