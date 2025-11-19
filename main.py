from fastapi import FastAPI

from agent.rag_of_coi import get_result

app = FastAPI()


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):

    result = get_result(name)

    return {"message": f"AI :- {result}"}
