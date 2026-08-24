import json
from dataset_detector import detect_dataset, print_summary

def main():
    print("Running Dataset Auto-Detection demo...")
    try:
        metadata = detect_dataset()
        print_summary(metadata)
        print("\nPaths dictionary returned by detect_dataset():")
        print(json.dumps(metadata, indent=4))
    except Exception as e:
        print(f"Failed to detect dataset: {e}")

if __name__ == '__main__':
    main()
