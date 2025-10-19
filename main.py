from data_preprocessing import preprocess
from model_training import train

def run_pipeline(csv_path="spam.csv", artifacts_dir="artifacts"):
    print("Step 1: Preprocessing")
    preprocess(csv_path=csv_path, artifacts_dir=artifacts_dir)
    print("\nStep 2: Training")
    train(artifacts_dir=artifacts_dir)

if __name__ == "__main__":
    run_pipeline()