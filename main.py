from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import spacy
from transformers import AutoTokenizer

app = FastAPI(title="NLP Text Analyzer")

nlp = spacy.load("en_core_web_sm")

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)


class TextInput(BaseModel):
    text: str


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/analyze")
def analyze(data: TextInput):

    text = data.text
    doc = nlp(text)

    sentences = [sent.text for sent in doc.sents]

    words = [
        token.text
        for token in doc
        if not token.is_space
    ]

    stopwords = [
        token.text
        for token in doc
        if token.is_stop
    ]

    punctuation = [
        token.text
        for token in doc
        if token.is_punct
    ]

    lemmas = [
        {
            "word": token.text,
            "lemma": token.lemma_
        }
        for token in doc
        if not token.is_space
    ]

    pos_tags = [
        {
            "word": token.text,
            "pos": token.pos_
        }
        for token in doc
        if not token.is_space
    ]

    entities = [
        {
            "entity": ent.text,
            "type": ent.label_
        }
        for ent in doc.ents
    ]

    transformer_tokens = tokenizer.tokenize(text)

    encoded = tokenizer(
        text,
        return_attention_mask=True
    )

    return {
        "sentences": sentences,
        "words": words,
        "word_count": len(words),
        "stopwords": stopwords,
        "punctuation": punctuation,
        "lemmas": lemmas,
        "pos_tags": pos_tags,
        "entities": entities,
        "transformer_tokens": transformer_tokens,
        "token_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"]
    }