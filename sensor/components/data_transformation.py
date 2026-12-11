
import sys

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline

from sensor.constant.training_pipeline import TARGET_COLUMN
from sensor.entity.artifact_entity import (
    DataTransformationArtifact,
    DataValidationArtifact,
)
from sensor.entity.config_entity import DataTransformationConfig
from sensor.exception import SensorException
from sensor.logger import logging
from sensor.ml.model.estimator import TargetValueMapping
from sensor.utils.main_utils import save_numpy_array_data, save_object

class DataTransformation:

    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        data_transformation_config: DataTransformationConfig,
    ):
        try:
            self.data_validation_artifact = data_validation_artifact
            self.data_transformation_config = data_transformation_config

        except Exception as e:
            raise SensorException(e, sys)

    @staticmethod
    def read_data(file_path) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)

        except Exception as e:
            raise SensorException(e, sys)

    @classmethod
    def get_data_transformer_object(cls) -> Pipeline:
        try:
            # Replace missing values with zero
            simple_imputer = SimpleImputer(
                strategy="constant",
                fill_value=0
            )

            # Scale features and reduce the impact of outliers
            robust_scaler = RobustScaler()

            preprocessor = Pipeline(
                steps=[
                    ("Imputer", simple_imputer),
                    ("RobustScaler", robust_scaler)
                ]
            )

            return preprocessor

        except Exception as e:
            raise SensorException(e, sys) from e

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            logging.info("Starting data transformation")

            # Read training and testing datasets
            train_df = DataTransformation.read_data(
                self.data_validation_artifact.valid_train_file_path
            )

            test_df = DataTransformation.read_data(
                self.data_validation_artifact.valid_test_file_path
            )

            preprocessor = self.get_data_transformer_object()

            # Separate training features and target
            input_feature_train_df = train_df.drop(
                columns=[TARGET_COLUMN],
                axis=1
            )

            target_feature_train_df = train_df[TARGET_COLUMN]

            # Convert target labels into integers
            target_feature_train_df = target_feature_train_df.map(
                TargetValueMapping().to_dict()
            ).astype(int)

            # Separate testing features and target
            input_feature_test_df = test_df.drop(
                columns=[TARGET_COLUMN],
                axis=1
            )

            target_feature_test_df = test_df[TARGET_COLUMN]

            # Convert target labels into integers
            target_feature_test_df = target_feature_test_df.map(
                TargetValueMapping().to_dict()
            ).astype(int)

            # Fit the preprocessor only on training data
            preprocessor_object = preprocessor.fit(
                input_feature_train_df
            )

            # Transform training data
            transformed_input_train_feature = (
                preprocessor_object.transform(
                    input_feature_train_df
                )
            )

            # Transform testing data using the same preprocessor
            transformed_input_test_feature = (
                preprocessor_object.transform(
                    input_feature_test_df
                )
            )

            logging.info("Data preprocessing completed")

            # Handle class imbalance only in training data
            smt = SMOTETomek(
                sampling_strategy="minority",
                random_state=42
            )

            input_feature_train_final, target_feature_train_final = (
                smt.fit_resample(
                    transformed_input_train_feature,
                    target_feature_train_df
                )
            )

            logging.info("Training data resampling completed")

            # Preserve the original testing data distribution
            input_feature_test_final = transformed_input_test_feature
            target_feature_test_final = target_feature_test_df

            # Combine training features and target
            train_arr = np.c_[
                input_feature_train_final,
                np.array(target_feature_train_final)
            ]

            # Combine testing features and target
            test_arr = np.c_[
                input_feature_test_final,
                np.array(target_feature_test_final)
            ]

            # Save transformed training data
            save_numpy_array_data(
                self.data_transformation_config.transformed_train_file_path,
                array=train_arr
            )

            # Save transformed testing data
            save_numpy_array_data(
                self.data_transformation_config.transformed_test_file_path,
                array=test_arr
            )

            # Save fitted preprocessing object
            save_object(
                self.data_transformation_config.transformed_object_file_path,
                preprocessor_object
            )

            # Prepare data transformation artifact
            data_transformation_artifact = DataTransformationArtifact(
                transformed_object_file_path=(
                    self.data_transformation_config.transformed_object_file_path
                ),
                transformed_train_file_path=(
                    self.data_transformation_config.transformed_train_file_path
                ),
                transformed_test_file_path=(
                    self.data_transformation_config.transformed_test_file_path
                )
            )

            logging.info(
                f"Data transformation artifact: {data_transformation_artifact}"
            )

            logging.info("Data transformation completed successfully")

            return data_transformation_artifact

        except Exception as e:
            raise SensorException(e, sys) from e