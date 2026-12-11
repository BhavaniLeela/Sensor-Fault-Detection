
import os
import sys
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sensor.exception import SensorException
from sensor.logger import logging

from sensor.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact
)

from sensor.entity.config_entity import ModelTrainerConfig

from sensor.ml.metric.classification_metric import (
    get_classification_score
)

from sensor.ml.model.estimator import SensorModel

from sensor.utils.main_utils import (
    load_numpy_array_data,
    save_object,
    load_object
)


class ModelTrainer:

    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifact: DataTransformationArtifact
    ):
        try:
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = (
                data_transformation_artifact
            )

        except Exception as e:
            raise SensorException(e, sys)


    def train_model(self, x_train, y_train):

        try:
            logging.info("Training tuned XGBoost model")

            model = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                min_child_weight=3,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1,
                random_state=42,
                n_jobs=4,
                eval_metric="logloss",
                tree_method="hist"
            )

            model.fit(x_train, y_train)

            logging.info("XGBoost training completed")

            return model

        except Exception as e:
            raise SensorException(e, sys)


    def initiate_model_trainer(self) -> ModelTrainerArtifact:

        try:
            logging.info("Starting model trainer")

            train_file_path = (
                self.data_transformation_artifact
                .transformed_train_file_path
            )

            test_file_path = (
                self.data_transformation_artifact
                .transformed_test_file_path
            )

            # Load transformed datasets
            train_arr = load_numpy_array_data(train_file_path)
            test_arr = load_numpy_array_data(test_file_path)

            x_train = train_arr[:, :-1]
            y_train = train_arr[:, -1].astype(int)

            x_test = test_arr[:, :-1]
            y_test = test_arr[:, -1].astype(int)

            logging.info(
                f"Resampled training shape: {x_train.shape}"
            )

            logging.info(
                f"Testing shape: {x_test.shape}"
            )

            # Load fitted preprocessor
            preprocessor = load_object(
                file_path=self.data_transformation_artifact
                .transformed_object_file_path
            )

            # Train using resampled training data
            model = self.train_model(x_train, y_train)

            # Locate original training dataset
            artifact_dir = os.path.dirname(
                os.path.dirname(
                    os.path.dirname(train_file_path)
                )
            )

            original_train_path = os.path.join(
                artifact_dir,
                "data_ingestion",
                "ingested",
                "train.csv"
            )

            # Load original non-resampled training data
            original_train_df = pd.read_csv(
                original_train_path
            )

            original_y_train = (
                original_train_df["class"]
                .map({"neg": 0, "pos": 1})
                .astype(int)
            )

            original_x_train = original_train_df.drop(
                columns=["class"]
            )

            original_x_train = original_x_train.replace(
                "na", np.nan
            )

            original_x_train = original_x_train.apply(
                pd.to_numeric,
                errors="raise"
            )

            # Maintain feature order
            if hasattr(preprocessor, "feature_names_in_"):
                original_x_train = original_x_train[
                    list(preprocessor.feature_names_in_)
                ]

            # Transform without resampling
            original_x_train = preprocessor.transform(
                original_x_train
            )

            # Generate predictions
            y_train_pred = model.predict(original_x_train)
            y_test_pred = model.predict(x_test)

            # Calculate metrics
            classification_train_metric = (
                get_classification_score(
                    y_true=original_y_train,
                    y_pred=y_train_pred
                )
            )

            classification_test_metric = (
                get_classification_score(
                    y_true=y_test,
                    y_pred=y_test_pred
                )
            )

            # Log training metrics
            logging.info(
                f"Training F1-score: "
                f"{classification_train_metric.f1_score}"
            )

            logging.info(
                f"Training precision: "
                f"{classification_train_metric.precision_score}"
            )

            logging.info(
                f"Training recall: "
                f"{classification_train_metric.recall_score}"
            )

            # Log testing metrics
            logging.info(
                f"Testing F1-score: "
                f"{classification_test_metric.f1_score}"
            )

            logging.info(
                f"Testing precision: "
                f"{classification_test_metric.precision_score}"
            )

            logging.info(
                f"Testing recall: "
                f"{classification_test_metric.recall_score}"
            )

            # Minimum performance check
            expected_score = (
                self.model_trainer_config.expected_accuracy
            )

            if classification_test_metric.f1_score < expected_score:
                raise Exception(
                    "Model failed minimum testing F1-score requirement"
                )

            # Check generalization gap
            diff = abs(
                classification_train_metric.f1_score
                - classification_test_metric.f1_score
            )

            logging.info(
                f"Training-testing F1-score difference: {diff}"
            )

            threshold = (
                self.model_trainer_config
                .overfitting_underfitting_threshold
            )

            if diff > threshold:
                logging.warning(
                    f"Potential overfitting detected. "
                    f"F1-score difference: {diff:.4f}. "
                    f"Configured threshold: {threshold}"
                )
            else:
                logging.info(
                    "Generalization gap within configured threshold"
                )

            # Create model directory
            model_dir_path = os.path.dirname(
                self.model_trainer_config.trained_model_file_path
            )

            os.makedirs(
                model_dir_path,
                exist_ok=True
            )

            # Combine preprocessor and trained model
            sensor_model = SensorModel(
                preprocessor=preprocessor,
                model=model
            )

            # Save trained model
            save_object(
                self.model_trainer_config.trained_model_file_path,
                obj=sensor_model
            )

            logging.info("Trained model saved successfully")

            # Create model trainer artifact
            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config
                .trained_model_file_path,

                train_metric_artifact=classification_train_metric,

                test_metric_artifact=classification_test_metric
            )

            logging.info(
                f"Model trainer artifact: {model_trainer_artifact}"
            )

            return model_trainer_artifact

        except Exception as e:
            raise SensorException(e, sys)
