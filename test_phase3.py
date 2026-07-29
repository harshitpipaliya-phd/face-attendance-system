from app.ai.face_engine import FaceEngine
import numpy as np

engine = FaceEngine()

faces = engine.detect_faces("test.jpg")

print("Faces detected:", len(faces))

if len(faces) == 0:
    print("❌ No face detected")
    exit()

for i, face in enumerate(faces):
    embedding = face.embedding
    print(f"Face {i+1} embedding length:", len(embedding))
    print("Sample embedding values:", embedding[:5])
