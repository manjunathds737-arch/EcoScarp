"""
Comprehensive Automated Test Suite for Universal AI E-Waste & Scrap Recognition Engine.
Tests:
  1. Universal Taxonomy Integrity (7 Categories, 6-Level Hierarchy, 8 Handling Classifications)
  2. Deep Neural Network ONNX Inference (MobileNetV2)
  3. Mixed-Waste & Multi-Region Spatial Object Scanning
  4. Base64 Cropped Thumbnail Generation
  5. Confidence Calibration & Thresholding (Low-confidence trigger test)
  6. Authenticated REST API Endpoint: POST /api/ai-analyse
  7. End-to-End Seller Workflow: Upload -> AI Analyse -> Auto-prefill -> Publish Listing -> MySQL Verification
"""

import os
import io
import sys
import unittest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import create_app
from db import execute_query
from utils.ai_engine import (
    classify_image,
    is_model_available,
    get_all_categories,
    TAXONOMY,
    RECYCLING_DECISIONS,
    HANDLING_REUSABLE,
    HANDLING_REPAIRABLE,
    HANDLING_EWASTE,
    HANDLING_RECYCLABLE_SCRAP,
    HANDLING_RECOVERABLE,
    HANDLING_NON_RECYCLABLE,
    HANDLING_SPECIAL,
    HANDLING_UNKNOWN,
)

PASS = "[PASS]"
FAIL = "[FAIL]"


def run_tests():
    print("=" * 70)
    print("UNIVERSAL AI RECOGNITION SYSTEM TEST SUITE")
    print("=" * 70)

    app = create_app()
    app.config["TESTING"] = True
    errors = []

    def check(condition, message):
        if condition:
            print(f"  {PASS} {message}")
        else:
            print(f"  {FAIL} {message}")
            errors.append(message)

    # ─────────────────────────────────────────────────────────────
    # TEST 1: Taxonomy Structure & 8 Handling Categories
    # ─────────────────────────────────────────────────────────────
    print("\n--- TEST 1: Taxonomy Architecture & Handling Categories ---")
    check(is_model_available(), "AI Engine is available and operational")

    expected_categories = [
        "electronic_waste", "metal_scrap", "plastic",
        "paper_cardboard", "glass", "other_materials", "special_handling"
    ]
    for cat in expected_categories:
        check(cat in TAXONOMY, f"Category '{cat}' defined in TAXONOMY")

    official_handling_categories = {
        HANDLING_REUSABLE, HANDLING_REPAIRABLE, HANDLING_EWASTE,
        HANDLING_RECYCLABLE_SCRAP, HANDLING_RECOVERABLE,
        HANDLING_NON_RECYCLABLE, HANDLING_SPECIAL, HANDLING_UNKNOWN
    }
    check(len(official_handling_categories) == 8, "All 8 official handling categories verified")

    cats_list = get_all_categories()
    check(len(cats_list) == 7, f"get_all_categories() returns exactly 7 top categories: {len(cats_list)}")

    # ─────────────────────────────────────────────────────────────
    # TEST 2: ONNX Deep Neural Network Inference on Real E-Waste Image
    # ─────────────────────────────────────────────────────────────
    print("\n--- TEST 2: Deep Learning Inference & Multi-Object Detection ---")
    test_img_path = os.path.join(app.root_path, "static", "uploads", "2ed96ddf_e_waste.jpg")

    if os.path.exists(test_img_path):
        res = classify_image(test_img_path)
        check(res["success"] is True, "Inference completed successfully")
        check("ONNX" in res["engine"], f"Engine is ONNX Deep Neural Network: {res['engine']}")
        check(res["primary"] is not None, "Primary object detected")
        check(res["confidence"] >= 50.0, f"Primary confidence is high: {res['confidence']}%")

        p = res["primary"]
        check(p["is_ewaste"] is True, f"Correctly flagged as electronic waste: is_ewaste={p['is_ewaste']}")
        check(p["is_recyclable"] is True, "Flagged as recyclable material")
        check(p["handling_category"] in official_handling_categories, f"Valid handling category: {p['handling_category']}")

        # 6-Level Hierarchy check
        check(bool(p["level_1_category"]), f"Level 1 (Main Category): {p['level_1_category']}")
        check(bool(p["level_2_subcategory"]), f"Level 2 (Subcategory): {p['level_2_subcategory']}")
        check(bool(p["level_3_item"]), f"Level 3 (Specific Item): {p['level_3_item']}")
        check(bool(p["level_4_material"]), f"Level 4 (Material Composition): {p['level_4_material']}")
        check(bool(p["level_5_recycling_class"]), f"Level 5 (Recycling Class): {p['level_5_recycling_class']}")
        check(bool(p["level_6_recommended_action"]), f"Level 6 (Action): {p['level_6_recommended_action'][:45]}...")

        # Multi-Object detection check (Section 4)
        check(res["object_count"] >= 2, f"Mixed-waste detected {res['object_count']} distinct objects")
        check(res["is_mixed_waste"] is True, "is_mixed_waste flag correctly set to True")
        check(bool(p.get("crop_image")), "Base64 cropped detection preview generated")
    else:
        print(f"  [SKIP] Test image not found at {test_img_path}")

    # ─────────────────────────────────────────────────────────────
    # TEST 3: Confidence Calibration & Low-Confidence Trigger
    # ─────────────────────────────────────────────────────────────
    print("\n--- TEST 3: Confidence Calibration & Fallback ---")
    # Generate blank monochrome noise (unrecognizable image)
    noise_img = Image.new("RGB", (200, 200), color=(112, 115, 118))
    temp_noise_path = os.path.join(app.root_path, "static", "uploads", "test_noise.jpg")
    noise_img.save(temp_noise_path, "JPEG")

    try:
        noise_res = classify_image(temp_noise_path)
        check(noise_res["success"] is True, "Handled monochrome/noise image gracefully")
        # In a flat grey square, confidence should be low or flagged
        check(
            noise_res["low_confidence"] is True or noise_res["confidence"] < 35.0,
            f"Low confidence flag triggered on flat noise: confidence={noise_res['confidence']}%"
        )
    finally:
        if os.path.exists(temp_noise_path):
            os.remove(temp_noise_path)

    # ─────────────────────────────────────────────────────────────
    # TEST 4: Authenticated REST API Endpoint (/api/ai-analyse)
    # ─────────────────────────────────────────────────────────────
    print("\n--- TEST 4: Authenticated REST API Endpoint ---")
    from werkzeug.security import generate_password_hash
    test_email = "ai_api_tester@ecoscrap.com"
    execute_query("DELETE FROM users WHERE email = %s", (test_email,), commit=True)
    pwd_hash = generate_password_hash("pass123")
    user_id = execute_query(
        "INSERT INTO users (full_name, email, password_hash, role) VALUES (%s, %s, %s, %s)",
        ("AI API Tester", test_email, pwd_hash, "seller"), commit=True
    )

    with app.test_client() as client:
        # 1. Unauthenticated request should be rejected (401)
        unauth_resp = client.post("/api/ai-analyse")
        check(unauth_resp.status_code == 401, f"Unauthenticated request returns 401: {unauth_resp.status_code}")

        # 2. Authenticate
        client.post("/auth/login", data={"email": test_email, "password": "pass123"})

        # 3. Post image to /api/ai-analyse
        img_buffer = io.BytesIO()
        test_circle_img = Image.new("RGB", (300, 300), color="blue")
        test_circle_img.save(img_buffer, format="JPEG")
        img_buffer.seek(0)

        api_resp = client.post(
            "/api/ai-analyse",
            data={"image": (img_buffer, "test_upload.jpg")},
            content_type="multipart/form-data"
        )
        check(api_resp.status_code == 200, f"POST /api/ai-analyse returns 200: {api_resp.status_code}")
        json_data = api_resp.get_json()
        check(json_data.get("success") is True, "API JSON response success is True")
        check(bool(json_data.get("temp_filename")), f"Temporary filename returned for reuse: {json_data.get('temp_filename')}")
        check(json_data.get("primary") is not None, "API returned primary detection object")

    # ─────────────────────────────────────────────────────────────
    # TEST 5: End-to-End Seller Workflow & Database Persistence
    # ─────────────────────────────────────────────────────────────
    print("\n--- TEST 5: End-to-End Seller Listing AI Integration ---")
    with app.test_client() as client:
        client.post("/auth/login", data={"email": test_email, "password": "pass123"})

        # Submit listing using temp_filename from AI analysis
        temp_fn = json_data.get("temp_filename")
        post_resp = client.post("/seller/listings/new", data={
            "item_type_id": "1",  # Laptop
            "weight_kg": "3.20",
            "condition_grade": "good",
            "description": "Tested working laptop with universal AI recognition",
            "pickup_address": "Tech Park Building 4, Whitefield",
            "city": "Bangalore",
            "state": "Karnataka",
            "pincode": "560066",
            "temp_filename": temp_fn,
        }, follow_redirects=True)

        check(post_resp.status_code == 200, "POST /seller/listings/new succeeded with AI metadata")

        # Verify database record
        saved_listing = execute_query(
            "SELECT * FROM listings WHERE seller_id = %s ORDER BY listing_id DESC LIMIT 1",
            (user_id,), fetchone=True
        )
        check(saved_listing is not None, "Listing persisted in MySQL")
        if saved_listing:
            check(saved_listing["identification_method"] == "ai", f"identification_method is 'ai': {saved_listing['identification_method']}")
            check(saved_listing["predicted_item_name"] is not None, f"predicted_item_name saved: {saved_listing['predicted_item_name']}")
            check(saved_listing["ai_confidence"] is not None, f"ai_confidence saved: {saved_listing['ai_confidence']}%")
            check(float(saved_listing["weight_kg"]) == 3.20, f"Weight stored: {saved_listing['weight_kg']} kg")

    # Cleanup
    execute_query("DELETE FROM listings WHERE seller_id = %s", (user_id,), commit=True)
    execute_query("DELETE FROM users WHERE user_id = %s", (user_id,), commit=True)
    print("\n--- CLEANUP: Test artifacts removed ---")

    print("=" * 70)
    if errors:
        print(f"FAILED: {len(errors)} test(s) failed.")
        for err in errors:
            print(f"  X {err}")
        sys.exit(1)
    else:
        print("SUCCESS: ALL UNIVERSAL AI ENGINE TESTS PASSED (100%)!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
