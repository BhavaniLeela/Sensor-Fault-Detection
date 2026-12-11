
import os
import sys

from pandas import DataFrame
from sklearn.model_selection import train_test_split

from sensor.exception import SensorException
from sensor.logger import logging
from sensor.entity.config_entity import DataIngestionConfig
from sensor.entity.artifact_entity import DataIngestionArtifact
from sensor.data_access.sensor_data import SensorData
from sensor.utils.main_utils import read_yaml_file
from sensor.constant.training_pipeline import (
    SCHEMA_FILE_PATH,
    TARGET_COLUMN
)


class DataIngestion:

    def __init__(
        self,
        data_ingestion_config: DataIngestionConfig
    ):
        try:
            self.data_ingestion_config = data_ingestion_config
            self._schema_config = read_yaml_file(
                SCHEMA_FILE_PATH
            )

        except Exception as e:
            raise SensorException(e, sys)

    def export_data_into_feature_store(self) -> DataFrame:
        try:
            logging.info(
                "Exporting data from MongoDB to feature store"
            )

            sensor_data = SensorData()

            dataframe = sensor_data.export_collection_as_dataframe(
                collection_name=(
                    self.data_ingestion_config.collection_name
                )
            )

            feature_store_file_path = (
                self.data_ingestion_config.feature_store_file_path
            )

            dir_path = os.path.dirname(
                feature_store_file_path
            )

            os.makedirs(dir_path, exist_ok=True)

            dataframe.to_csv(
                feature_store_file_path,
                index=False,
                header=True
            )

            return dataframe

        except Exception as e:
            raise SensorException(e, sys)

    def split_data_as_train_test(
        self,
        dataframe: DataFrame
    ) -> None:
        try:
            # Reproducible and stratified train-test split
            train_set, test_set = train_test_split(
                dataframe,
                test_size=(
                    self.data_ingestion_config.train_test_split_ratio
                ),
                random_state=42,
                stratify=dataframe[TARGET_COLUMN]
            )

            logging.info("Train-test split completed")

            logging.info(
                f"Training dataset shape: {train_set.shape}"
            )

            logging.info(
                f"Testing dataset shape: {test_set.shape}"
            )

            logging.info(
                f"Training class distribution:\n"
                f"{train_set[TARGET_COLUMN].value_counts()}"
            )

            logging.info(
                f"Testing class distribution:\n"
                f"{test_set[TARGET_COLUMN].value_counts()}"
            )

            dir_path = os.path.dirname(
                self.data_ingestion_config.training_file_path
            )

            os.makedirs(dir_path, exist_ok=True)

            train_set.to_csv(
                self.data_ingestion_config.training_file_path,
                index=False,
                header=True
            )

            test_set.to_csv(
                self.data_ingestion_config.testing_file_path,
                index=False,
                header=True
            )

            logging.info(
                "Training and testing datasets saved successfully"
            )

        except Exception as e:
            raise SensorException(e, sys)

    
    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            dataframe = self.export_data_into_feature_store()

            logging.info(
                f"Original dataset shape: {dataframe.shape}"
            )

            # Remove unnecessary columns
            dataframe = dataframe.drop(
                columns=self._schema_config["drop_columns"]
            )

            # Count duplicate records
            duplicate_count = int(
                dataframe.duplicated().sum()
            )

            logging.info(
                f"Duplicate records found: {duplicate_count}"
            )

            # Remove duplicates before splitting
            dataframe = dataframe.drop_duplicates(
                keep="first"
            ).reset_index(drop=True)

            logging.info(
                f"Dataset shape after removing duplicates: "
                f"{dataframe.shape}"
            )

            logging.info(
                f"Class distribution after cleaning:\n"
                f"{dataframe[TARGET_COLUMN].value_counts()}"
            )

            # Perform stratified train-test split
            self.split_data_as_train_test(
                dataframe=dataframe
            )

            data_ingestion_artifact = DataIngestionArtifact(
                trained_file_path=(
                    self.data_ingestion_config.training_file_path
                ),
                test_file_path=(
                    self.data_ingestion_config.testing_file_path
                )
            )

            logging.info(
                f"Data ingestion artifact: {data_ingestion_artifact}"
            )

            return data_ingestion_artifact

        except Exception as e:
            raise SensorException(e, sys)
