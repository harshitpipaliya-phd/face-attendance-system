import sqlite3
import os

db_path = "attendance.db"

if not os.path.exists(db_path):
    print("attendance.db NOT found in project root")
    exit()

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()

print("Database found")
print("Tables in attendance.db:")
for table in tables:
    print("-", table[0])

# Check for data in tables
print("\nChecking for data:")

cursor.execute("SELECT COUNT(*) FROM students")
student_count = cursor.fetchone()[0]
print(f"Students: {student_count}")

cursor.execute("SELECT COUNT(*) FROM face_embeddings")
embedding_count = cursor.fetchone()[0]
print(f"Face embeddings: {embedding_count}")

cursor.execute("SELECT COUNT(*) FROM attendance")
attendance_count = cursor.fetchone()[0]
print(f"Attendance records: {attendance_count}")

conn.close()
