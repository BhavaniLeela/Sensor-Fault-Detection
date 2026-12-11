
import sys
import pandas as pd
from dataclasses import asdict, is_dataclass

from sensor.exception import SensorException
from sensor.logger import logging

from sensor.entity.artifact_entity import (
    DataValidationArtifact,
    ModelTrainerArtifact,
    ModelEvaluationArtifact
)

from sensor.entity.config_entity import ModelEvaluationConfig
from sensor.ml.metric.classification_metric import get_classification_score
from sensor.ml.model.estimator import ModelResolver, TargetValueMapping
from sensor.utils.main_utils import load_object, write_yaml_file
from sensor.constant.training_pipeline import TARGET_COLUMN


class ModelEvaluation:

    def __init__(
        self,
        model_eval_config: ModelEvaluationConfig,
        data_validation_artifact: DataValidationArtifact,
        model_trainer_artifact: ModelTrainerArtifact
    ):
        try:
            self.model_eval_config = model_eval_config
            self.data_validation_artifact = data_validation_artifact
            self.model_trainer_artifact = model_trainer_artifact

        except Exception as e:
            raise SensorException(e, sys)

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            logging.info("Starting model evaluation")

            # Use only the test dataset
            valid_test_file_path = (
                self.data_validation_artifact.valid_test_file_path
            )

            test_df = pd.read_csv(valid_test_file_path)

            # Encode target labels
            y_true = test_df[TARGET_COLUMN].map(
                TargetValueMapping().to_dict()
            ).astype(int)

            # Separate input features
            df = test_df.drop(columns=[TARGET_COLUMN])

            train_model_file_path = (
                self.model_trainer_artifact.trained_model_file_path
            )

            model_resolver = ModelResolver()

            # Load and evaluate the newly trained model
            train_model = load_object(
                file_path=train_model_file_path
            )

            y_trained_pred = train_model.predict(df)

            trained_metric = get_classification_score(
                y_true,
                y_trained_pred
            )

            # Default values when no previous model exists
            is_model_accepted = True
            latest_model_path = None
            latest_metric = None
            improved_accuracy = None

            # Compare with the existing model
            if model_resolver.is_model_exists():

                latest_model_path = (
                    model_resolver.get_best_model_path()
                )

                latest_model = load_object(
                    file_path=latest_model_path
                )

                y_latest_pred = latest_model.predict(df)

                latest_metric = get_classification_score(
                    y_true,
                    y_latest_pred
                )

                improved_accuracy = float(
                    trained_metric.f1_score
                    - latest_metric.f1_score
                )

                is_model_accepted = (
                    improved_accuracy
                    > self.model_eval_config.change_threshold
                )

                logging.info(
                    f"Existing model F1-score: {latest_metric.f1_score}"
                )

                logging.info(
                    f"New model F1-score: {trained_metric.f1_score}"
                )

                logging.info(
                    f"Model improvement: {improved_accuracy}"
                )

            # Create model evaluation artifact
            model_evaluation_artifact = ModelEvaluationArtifact(
                is_model_accepted=is_model_accepted,
                improved_accuracy=improved_accuracy,
                best_model_path=latest_model_path,
                trained_model_path=train_model_file_path,
                train_model_metric_artifact=trained_metric,
                best_model_metric_artifact=latest_metric
            )

            # Convert artifact into report dictionary
            if is_dataclass(model_evaluation_artifact):
                model_eval_report = asdict(
                    model_evaluation_artifact
                )
            else:
                model_eval_report = (
                    model_evaluation_artifact.__dict__
                )

            # Save evaluation report
            write_yaml_file(
                self.model_eval_config.report_file_path,
                model_eval_report
            )

            logging.info(
                f"Model evaluation artifact: {model_evaluation_artifact}"
            )

            logging.info("Model evaluation completed")

            return model_evaluation_artifact

        except Exception as e:
            raise SensorException(e, sys) from e
