from fastapi import UploadFile
import json

async def read_image_bytes(file: UploadFile) -> bytes:
    return await file.read()

def validate_image_format(file: UploadFile) -> bool:
    allowed_formats = ["image/jpeg", "image/png", "image/jpg"]
    return file.content_type in allowed_formats

def serialize_embedding(embedding: list) -> str:
    return json.dumps(embedding)

def deserialize_embedding(embedding_str: str) -> list:
    return json.loads(embedding_str)