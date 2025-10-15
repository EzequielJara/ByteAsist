from fastapi import FastAPI, Request
from transformers import pipeline

app = FastAPI()
qa = pipeline("question-answering", model="distilbert-base-uncased")

@app.post("/byteasist")
async def responder(req: Request):
    body = await req.json()
    pregunta = body["mensaje"]
    contexto = "En AndesGestión, las ventas se registran desde el módulo principal."
    respuesta = qa(question=pregunta, context=contexto)["answer"]
    return {"respuesta": respuesta}
