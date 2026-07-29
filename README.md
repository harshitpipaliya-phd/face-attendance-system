# Face Recognition Attendance System v2.0

A production-ready, enterprise-grade face recognition attendance system built with FastAPI, InsightFace, FAISS, and async SQLAlchemy. The system provides high-performance face detection, recognition, and attendance marking with advanced quality validation and scalable architecture.

## 🚀 Key Features

### Core Functionality
- **Advanced Face Detection**: InsightFace with RetinaFace detector and ArcFace embedder
- **Multi-face Processing**: Handles multiple faces in classroom images simultaneously
- **FAISS-Powered Matching**: Fast similarity search with L2-normalized embeddings
- **Quality Validation**: Blur detection, size validation, and face quality assessment
- **Confidence Thresholding**: Configurable thresholds for PRESENT/UNCONFIRMED/UNKNOWN states

### Enterprise Features
- **Async Operations**: Full async/await support for high concurrency
- **Duplicate Prevention**: Prevents same student marking across images and sessions
- **Class/Division Filtering**: Scoped matching within educational contexts
- **JWT Authentication**: Bearer token security with configurable expiry
- **Audit Logging**: Comprehensive logging with request IDs and structured events
- **Background Processing**: Support for heavy operations without blocking

### Performance & Scalability
- **<2s Processing**: Optimized for real-time classroom attendance
- **FAISS Indexing**: Sub-linear search complexity for large student databases
- **Async Database**: PostgreSQL with async drivers for production scale
- **Memory Efficient**: Streaming image processing, no permanent storage
- **Docker Optimized**: Multi-architecture support (CPU/GPU)

### Multi-Image Gallery Feature
- **Multi-Image Per Student**: Uses ALL available ERP images per student (front/side/up/down)
- **Improved Matching**: Compares classroom faces against entire gallery per student
- **Best Score Wins**: Each classroom face matched against all student images
- **Performance Caps**: Max 5 images per student, 5000 total embeddings
- **Side-Face Support**: Better matching for non-front-facing classroom photos

### Production Ready
- **Health Checks**: Detailed system health monitoring
- **Error Handling**: Comprehensive exception handling and rollback
- **Input Validation**: Strict validation for all endpoints
- **Rate Limiting**: Built-in support for request throttling
- **Monitoring**: Structured logging for observability

## 📡 API Endpoints

### POST /api/v1/enroll
Enroll a new student with face recognition.

**Authentication:** Bearer Token Required

**Request (multipart/form-data):**
- `student_id` (str): Unique student identifier
- `name` (str): Full student name
- `class_name` (str): Class (e.g., "10A")
- `division` (str): Division (e.g., "A")
- `file` (file): High-quality face image (JPG/PNG, min 64x64px)

**Response (200):**
```json
{
  "success": true,
  "message": "Student 'John Doe' enrolled successfully",
  "student_id": "S001",
  "name": "John Doe",
  "class_name": "10A",
  "division": "A",
  "faces_detected": 1,
  "embedding_length": 512
}
```

**Error Responses:**
- `400`: Invalid input, multiple faces, low quality face
- `401`: Unauthorized
- `500`: Server error

### POST /api/v1/attendance
Process classroom image and mark attendance.

**Authentication:** Bearer Token Required

**Request (multipart/form-data):**
- `file` (file): Classroom image with multiple faces
- `class_id` (str): Target class identifier
- `division` (str): Target division identifier
- `date` (str): Attendance date (YYYY-MM-DD)
- `subject` (str): Subject name
- `confidence_threshold` (float): Matching threshold (0.0-1.0, default 0.80)

**Response (200):**
```json
{
  "success": true,
  "message": "Processed 5 faces. Matched: 4, Unknown: 1, Marked: 3",
  "total_faces_detected": 5,
  "total_matched": 4,
  "total_unknown": 1,
  "attendance_marked": 3,
  "details": [
    {
      "student_id": "S001",
      "status": "PRESENT",
      "confidence": 0.94
    },
    {
      "student_id": "S002",
      "status": "UNCONFIRMED",
      "confidence": 0.76
    },
    {
      "student_id": "S003",
      "status": "DUPLICATE",
      "confidence": 0.91
    },
    {
      "student_id": "S004",
      "status": "ALREADY_MARKED",
      "confidence": 0.88
    },
    {
      "student_id": null,
      "status": "UNKNOWN",
      "confidence": 0.0
    }
  ]
}
```

**Status Codes:**
- `PRESENT`: High confidence match (≥ threshold)
- `UNCONFIRMED`: Low confidence match (< threshold)
- `UNKNOWN`: No match found
- `DUPLICATE`: Same student in multiple images
- `ALREADY_MARKED`: Already marked for this session
- `LOW_QUALITY`: Face failed quality validation

### GET /health
Detailed health check endpoint.

**Response (200):**
```json
{
  "status": "healthy",
  "database": "connected",
  "face_engine": "initialized",
  "faiss": "ready"
}
```

## Status Codes

- **PRESENT**: Face matched with confidence >= threshold
- **UNCONFIRMED**: Face matched but confidence < threshold
- **UNKNOWN**: No matching face found
- **DUPLICATE**: Same student appeared multiple times in image
- **ALREADY_MARKED**: Student already marked for this date/class/division/subject

## Error Codes

- `400`: Invalid image format, invalid date format, validation errors
- `401`: Unauthorized (invalid/missing JWT token)
- `500`: Internal server error

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set environment variables (optional):
   ```bash
   export DATABASE_URL="sqlite:///./attendance.db"
   export JWT_SECRET="your-secret-key"
   export CONFIDENCE_THRESHOLD="0.80"
   ```
4. Run the application:
   ```bash
   uvicorn main:app --reload
   ```

## Docker Deployment

Build and run with Docker:
```bash
docker build -t face-attendance .
docker run -p 7860:7860 face-attendance
```

## Hugging Face Spaces Deployment

1. Create a new Space on Hugging Face
2. Upload the code and Dockerfile
3. Set environment variables in Space settings:
   - `DATABASE_URL`: Your database URL
   - `JWT_SECRET`: Secure random string
   - `CONFIDENCE_THRESHOLD`: Default 0.80
4. The app will start automatically on port 7860

## Testing

Run unit tests:
```bash
pytest app/tests/
```

Run integration tests:
```bash
python test_enrollment_integration.py
```

## Performance

- **Processing Time**: <2 seconds per image (typical classroom with 20-30 faces)
- **Face Detection**: RetinaFace (fast and accurate)
- **Embedding Generation**: ArcFace 512-d vectors
- **Matching**: Cosine similarity with configurable threshold

## Security

- JWT Bearer token authentication required for all endpoints
- Images are processed in memory, not stored permanently
- Audit logging for all attendance operations
- Input validation for all parameters

## Production Checklist

- [ ] Set strong JWT_SECRET
- [ ] Configure PostgreSQL database
- [ ] Enable HTTPS
- [ ] Set up monitoring/logging
- [ ] Configure backup strategy
- [ ] Test with real classroom images
- [ ] Validate performance with expected load

## Monitoring

- Check application logs in `logs/` directory
- Monitor API response times
- Track attendance marking success rates
- Alert on high error rates

## Architecture

```
app/
├── api/           # FastAPI routes
├── core/          # Configuration and security
├── database/      # Models and database setup
├── schemas/       # Pydantic models
├── services/      # Business logic
├── ai/            # Face recognition engine
├── utils/         # Utilities and logging
└── tests/         # Unit and integration tests
```

---

## Debugging ERP Gallery Build

If you encounter issues with multi-image gallery matching or want to verify ERP data, use the debug script.

### Running the Debug Script

```bash
# With CLI arguments
python debug_gallery_build.py \
    --sub_institute_id "your_sub_institute_id" \
    --standard_id "your_standard_id" \
    --year "2025"

# With environment variables
export ERP_SUB_INSTITUTE_ID="your_sub_institute_id"
export ERP_STANDARD_ID="your_standard_id"
export ERP_YEAR="2025"
export ERP_USER_NAME="your_username"
python debug_gallery_build.py --sub_institute_id "$ERP_SUB_INSTITUTE_ID" --standard_id "$ERP_STANDARD_ID" --year "$ERP_YEAR"
```

### What the Debug Script Does

1. **Fetch students from ERP**: Retrieves all student records from `allCapturedImage`
2. **Multi-image gallery**: Groups all images per student (front/side/up/down)
3. **Download images**: Downloads all valid images per student
4. **Gallery statistics**: Reports:
   - Total unique students
   - Total images downloaded
   - Images per student breakdown
   - Performance caps applied
5. **Save samples**: Downloads up to 2 sample images per student to `./debug_downloads/`

### Debug Output Interpretation

| Scenario | Likely Cause |
|----------|-------------|
| "No students returned" | ERP API credentials or parameters are incorrect |
| "0 unique students" | Empty response from ERP |
| "Students with no images" | Image download failures or invalid URLs |

### Performance Caps

The gallery build enforces these limits:
- **Max images per student**: 5 (most recent by `created_on`)
- **Max total embeddings**: 5000

---

## Debugging ERP Embeddings

If you encounter errors like "No ERP student embeddings available" or "Could not extract embeddings from any student images", use the debug script to diagnose the issue.

### Running the Debug Script

```bash
# With environment variables
export ERP_SUB_INSTITUTE_ID="your_sub_institute_id"
export ERP_STANDARD_ID="your_standard_id"
export ERP_YEAR="2025"
export ERP_USER_NAME="your_username"
python debug_erp_embeddings.py

# With CLI arguments
python debug_erp_embeddings.py \
    --sub_institute_id "your_sub_institute_id" \
    --standard_id "your_standard_id" \
    --year "2025" \
    --user_name "your_username"
```

### What the Debug Script Does

1. **Fetch students from ERP**: Retrieves the full student list and logs the response structure
2. **Download sample images**: Downloads the first 5 student images to `./debug_downloads/`
3. **Face detection test**: Runs face detection on downloaded images to verify they contain detectable faces

### Debug Output Interpretation

| Scenario | Likely Cause |
|----------|-------------|
| "Total ERP students: 0" | ERP API credentials or parameters are incorrect |
| "Downloaded images: 0" | Student image URLs are invalid or inaccessible |
| "Faces detected: 0" | Downloaded images don't contain valid faces or are corrupt |

### Manual Inspection

After running the debug script, check the `./debug_downloads/` directory:
- Images should be valid JPG/PNG files
- Each image should contain a clear, front-facing face
- Images should be at least 64x64 pixels
