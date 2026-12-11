
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from sensor.constant.training_pipeline import (
    SCHEMA_FILE_PATH,
    TARGET_COLUMN
)

from sensor.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact
)

from sensor.entity.config_entity import DataValidationConfig
from sensor.exception import SensorException
from sensor.logger import logging
from sensor.utils.main_utils import read_yaml_file, write_yaml_file


class DataValidation:

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config

            self._schema_config = read_yaml_file(
                SCHEMA_FILE_PATH
            )

        except Exception as e:
            raise SensorException(e, sys)

    @staticmethod
    def read_data(file_path) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)

        except Exception as e:
            raise SensorException(e, sys)

    def validate_number_of_columns(
        self,
        dataframe: pd.DataFrame
    ) -> bool:
        try:
            required_columns = len(
                self._schema_config["columns"]
            )

            actual_columns = len(dataframe.columns)

            logging.info(
                f"Required number of columns: {required_columns}"
            )

            logging.info(
                f"Actual number of columns: {actual_columns}"
            )

            return required_columns == actual_columns

        except Exception as e:
            raise SensorException(e, sys)

    def is_numerical_column_exist(
        self,
        dataframe: pd.DataFrame
    ) -> bool:
        try:
            numerical_columns = (
                self._schema_config["numerical_columns"]
            )

            missing_columns = [
                column for column in numerical_columns
                if column not in dataframe.columns
            ]

            logging.info(
                f"Missing numerical columns: {missing_columns}"
            )

            return len(missing_columns) == 0

        except Exception as e:
            raise SensorException(e, sys)

    def detect_dataset_drift(
        self,
        base_df,
        current_df,
        threshold=0.05
    ) -> bool:
        try:
            status = True
            report = {}

            # Exclude the target column
            feature_columns = [
                column
                for column in self._schema_config["numerical_columns"]
                if column != TARGET_COLUMN
            ]

            # Bonferroni correction for multiple tests
            adjusted_threshold = (
                threshold / max(len(feature_columns), 1)
            )

            drifted_columns = []
            untestable_columns = []

            for column in feature_columns:

                # Convert readings into numeric values
                d1 = pd.to_numeric(
                    base_df[column],
                    errors="raise"
                ).replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()

                d2 = pd.to_numeric(
                    current_df[column],
                    errors="raise"
                ).replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()

                # Handle features without usable values
                if d1.empty or d2.empty:

                    report[column] = {
                        "p_value": None,
                        "drift_status": None,
                        "reason": "Insufficient valid values"
                    }

                    untestable_columns.append(column)
                    status = False

                    continue

                # Perform KS statistical test
                result = ks_2samp(d1, d2)

                p_value = float(result.pvalue)

                drift_found = bool(
                    p_value < adjusted_threshold
                )

                if drift_found:
                    status = False
                    drifted_columns.append(column)

                report[column] = {
                    "p_value": p_value,
                    "ks_statistic": float(result.statistic),
                    "threshold": float(adjusted_threshold),
                    "drift_status": drift_found
                }

            drift_report_file_path = (
                self.data_validation_config.drift_report_file_path
            )

            dir_path = os.path.dirname(
                drift_report_file_path
            )

            os.makedirs(dir_path, exist_ok=True)

            write_yaml_file(
                file_path=drift_report_file_path,
                content=report
            )

            logging.info(
                f"Adjusted drift threshold: {adjusted_threshold}"
            )

            logging.info(
                f"Drifted columns: {drifted_columns}"
            )

            logging.info(
                f"Untestable columns: {untestable_columns}"
            )

            logging.info(
                f"Dataset drift validation status: {status}"
            )

            return status

        except Exception as e:
            raise SensorException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            logging.info("Starting data validation")

            train_file_path = (
                self.data_ingestion_artifact.trained_file_path
            )

            test_file_path = (
                self.data_ingestion_artifact.test_file_path
            )

            train_dataframe = self.read_data(train_file_path)
            test_dataframe = self.read_data(test_file_path)

            errors = []

            # Validate training dataset
            if not self.validate_number_of_columns(
                train_dataframe
            ):
                errors.append(
                    "Training dataset has incorrect column count"
                )

            # Validate testing dataset
            if not self.validate_number_of_columns(
                test_dataframe
            ):
                errors.append(
                    "Testing dataset has incorrect column count"
                )

            # Validate numerical feature names
            if not self.is_numerical_column_exist(
                train_dataframe
            ):
                errors.append(
                    "Training dataset is missing numerical columns"
                )

            if not self.is_numerical_column_exist(
                test_dataframe
            ):
                errors.append(
                    "Testing dataset is missing numerical columns"
                )

            # Stop if schema validation fails
            if errors:
                raise ValueError("\n".join(errors))

            logging.info("Schema validation successful")

            # Detect dataset drift
            status = self.detect_dataset_drift(
                base_df=train_dataframe,
                current_df=test_dataframe
            )

            if not status:
                logging.warning(
                    "Drift or insufficient data detected. "
                    "Review the drift report."
                )

            data_validation_artifact = DataValidationArtifact(
                validation_status=status,
                valid_train_file_path=train_file_path,
                valid_test_file_path=test_file_path,
                invalid_train_file_path=None,
                invalid_test_file_path=None,
                drift_report_file_path=(
                    self.data_validation_config.drift_report_file_path
                )
            )

            logging.info(
                f"Data validation artifact: {data_validation_artifact}"
            )

            return data_validation_artifact

        except Exception as e:
            raise SensorException(e, sys)
