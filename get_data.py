import os
from sensor.data_access.sensor_data import SensorData
from sensor.constant.training_pipeline import DATA_INGESTION_COLLECTION_NAME
from main import set_env_variable

if __name__ == "__main__":

    base_dir = os.path.dirname(os.path.abspath(__file__))

    data_file_path = os.path.join(
        base_dir, "aps_failure_training_set1.csv"
    )

    env_file_path = os.path.join(base_dir, "env.yaml")

    set_env_variable(env_file_path)

    print("Connecting to MongoDB...")

    sd = SensorData()

    print("Uploading dataset...")

    sd.save_csv_file(
        file_path=data_file_path,
        collection_name=DATA_INGESTION_COLLECTION_NAME
    )

    print("Dataset uploaded successfully!")