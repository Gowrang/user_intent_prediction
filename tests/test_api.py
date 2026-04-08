"""
API Validation Tests

Tests the FastAPI endpoints with sample predictions.
"""

import sys
import time

import requests


BASE_URL = "http://localhost:8000"


def wait_for_api(timeout: int = 30) -> bool:
    """Wait for the API to become available."""
    print(f"Waiting for API at {BASE_URL}...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=2)
            if response.status_code == 200:
                print("API is ready!")
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(1)
    return False


def test_health():
    """Test health endpoint."""
    print("\n=== Testing /health ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    data = response.json()
    print(f"Response: {data}")
    assert response.status_code == 200
    assert data["status"] == "healthy"
    print("✓ Health check passed")
    return data


def test_info():
    """Test model info endpoint."""
    print("\n=== Testing /info ===")
    response = requests.get(f"{BASE_URL}/info")
    print(f"Status: {response.status_code}")
    data = response.json()
    print(f"Model type: {data['model_type']}")
    print(f"Threshold: {data['threshold']}")
    print(f"Labels: {data['labels']}")
    assert response.status_code == 200
    print("✓ Info endpoint passed")
    return data


def test_single_prediction():
    """Test single prediction endpoint."""
    print("\n=== Testing /predict (single) ===")

    test_cases = [
        "I can't log into my account and need to reset my password",
        "My payment failed but I was still charged twice",
        "Where is my order? The tracking shows delivered but I didn't receive it",
        "I want to upgrade to the premium plan",
        "The API is returning 500 errors when I call the users endpoint",
        "I want a refund and also want to cancel my subscription",
    ]

    for text in test_cases:
        response = requests.post(
            f"{BASE_URL}/predict",
            json={"text": text},
        )
        assert response.status_code == 200
        data = response.json()

        print(f"\nInput: {text[:60]}...")
        print(f"Predicted: {data['predicted_intents']}")

        # Show top 3 confidence scores
        scores = sorted(
            data["confidence_scores"].items(), key=lambda x: x[1], reverse=True
        )[:3]
        print(f"Top scores: {', '.join(f'{k}: {v:.3f}' for k, v in scores)}")

    print("\n✓ Single prediction tests passed")


def test_batch_prediction():
    """Test batch prediction endpoint."""
    print("\n=== Testing /predict/batch ===")

    texts = [
        "I need help with billing",
        "How do I change my password?",
        "The shipping is taking too long",
        "I want to cancel my account",
        "The API documentation is unclear",
    ]

    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={"texts": texts},
    )
    assert response.status_code == 200
    data = response.json()

    print(f"Batch size: {data['count']}")
    assert data["count"] == len(texts)

    for i, (text, pred) in enumerate(zip(texts, data["predictions"])):
        print(f"\n[{i+1}] {text}")
        print(f"    Predicted: {pred['predicted_intents']}")

    print("\n✓ Batch prediction tests passed")


def test_labels():
    """Test labels endpoint."""
    print("\n=== Testing /labels ===")
    response = requests.get(f"{BASE_URL}/labels")
    print(f"Status: {response.status_code}")
    labels = response.json()
    print(f"Available labels: {labels}")
    assert response.status_code == 200
    assert isinstance(labels, list)
    assert len(labels) > 0
    print("✓ Labels endpoint passed")


def test_error_handling():
    """Test error handling."""
    print("\n=== Testing error handling ===")

    # Empty text
    response = requests.post(f"{BASE_URL}/predict", json={"text": ""})
    print(f"Empty text response: {response.status_code}")
    assert response.status_code == 422  # Validation error

    # Missing text field
    response = requests.post(f"{BASE_URL}/predict", json={})
    print(f"Missing text response: {response.status_code}")
    assert response.status_code == 422

    print("✓ Error handling tests passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("INTENT CLASSIFICATION API TESTS")
    print("=" * 60)

    if not wait_for_api():
        print("ERROR: API not available. Make sure the server is running.")
        print("Run: cd src && uvicorn app:app --reload")
        sys.exit(1)

    try:
        test_health()
        test_info()
        test_labels()
        test_single_prediction()
        test_batch_prediction()
        test_error_handling()

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED ✓")
        print("=" * 60)

    except AssertionError as e:
        print(f"\nTEST FAILED: {e}")
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        print(f"\nREQUEST ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    run_all_tests()
