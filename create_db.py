from app.database.database import engine, Base
from app.database.models import Student, FaceEmbedding, Attendance

def create_database():
    print("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully!")

if __name__ == "__main__":
    create_database()