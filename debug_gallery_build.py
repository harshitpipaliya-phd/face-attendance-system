"""
Debug script for gallery build process.
Tests ERP fetch and gallery embedding extraction.
"""
import asyncio
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from app.integrations.erp_client import fetch_and_process_erp_students, MAX_IMAGES_PER_STUDENT
from app.ai.face_detector import get_face_detector


async def debug_gallery_build(
    sub_institute_id: str,
    standard_id: str,
    division_id: str,
    year: str,
    output_dir: str = "./debug_downloads"
):
    """
    Debug the gallery build process from ERP.
    
    Args:
        sub_institute_id: Sub-institute ID
        standard_id: Standard/class ID
        year: Academic year
        output_dir: Directory to save sample images
    """
    print("=" * 60)
    print("DEBUG: Gallery Build Process")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get face detector
    face_detector = get_face_detector()
    
    # Fetch and process ERP students
    print(f"\nFetching students from ERP...")
    print(f"  sub_institute_id: {sub_institute_id}")
    print(f"  standard_id: {standard_id}")
    print(f"  division_id: {division_id}")
    print(f"  year: {year}")
    
    student_images_by_id = await fetch_and_process_erp_students(
        sub_institute_id=sub_institute_id,
        standard_id=standard_id,
        division_id=division_id,
        year=year,
        face_detector=face_detector
    )
    
    if not student_images_by_id:
        print("\nERROR: No students returned from ERP!")
        return
    
    # Summary statistics
    unique_students = len(student_images_by_id)
    total_images = sum(len(images) for images in student_images_by_id.values())
    
    print("\n" + "-" * 60)
    print("SUMMARY STATISTICS")
    print("-" * 60)
    print(f"  Total unique students: {unique_students}")
    print(f"  Total images downloaded: {total_images}")
    print(f"  Max images per student: {MAX_IMAGES_PER_STUDENT}")
    
    # Per-student breakdown
    print("\n" + "-" * 60)
    print("PER-STUDENT BREAKDOWN")
    print("-" * 60)
    
    students_with_images = []
    
    for student_id, images_list in sorted(student_images_by_id.items()):
        num_images = len(images_list)
        print(f"  Student {student_id}: {num_images} images")
        
        if num_images > 0:
            students_with_images.append(student_id)
            
            # Save up to 2 sample images per student
            for idx, image_entry in enumerate(images_list[:2]):
                stu_image = image_entry.get("stu_image", f"image_{idx}.jpg")
                image_bytes = image_entry.get("image_bytes")
                
                if image_bytes:
                    # Create student directory
                    student_dir = os.path.join(output_dir, str(student_id))
                    os.makedirs(student_dir, exist_ok=True)
                    
                    # Save image
                    ext = os.path.splitext(stu_image)[1] or ".jpg"
                    filename = f"sample_{idx}{ext}"
                    filepath = os.path.join(student_dir, filename)
                    
                    with open(filepath, "wb") as f:
                        f.write(image_bytes)
                    
                    print(f"    -> Saved sample: {filepath}")
    
    # Summary
    print("\n" + "-" * 60)
    print("FINAL SUMMARY")
    print("-" * 60)
    print(f"  Students with at least 1 image: {len(students_with_images)}")
    print(f"  Students with no images: {unique_students - len(students_with_images)}")
    print(f"  Sample images saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Debug gallery build process")
    parser.add_argument("--sub_institute_id", required=True, help="Sub-institute ID")
    parser.add_argument("--standard_id", required=True, help="Standard/class ID")
    parser.add_argument("--division_id", required=True, help="Division ID")
    parser.add_argument("--year", required=True, help="Academic year")
    parser.add_argument("--output_dir", default="./debug_downloads", help="Output directory for samples")
    
    args = parser.parse_args()
    
    asyncio.run(debug_gallery_build(
        sub_institute_id=args.sub_institute_id,
        standard_id=args.standard_id,
        division_id=args.division_id,
        year=args.year,
        output_dir=args.output_dir
    ))
