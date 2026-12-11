
import sys
import json
from typing import Optional

import numpy as np
import pandas as pd

from sensor.configuration.mongo_db_connection import MongoDBClient
from sensor.constant.database import DATABASE_NAME
from sensor.exception import SensorException


class SensorData:

    def __init__(self):
        try:
            self.mongo_client = MongoDBClient(
                database_name=DATABASE_NAME
            )

        except Exception as e:
            raise SensorException(e, sys)

    def save_csv_file(
        self,
        file_path,
        collection_name: str,
        database_name: Optional[str] = None
    ):
        try:
            data_frame = pd.read_csv(file_path)

            data_frame.reset_index(
                drop=True,
                inplace=True
            )

            records = list(
                json.loads(
                    data_frame.T.to_json()
                ).values()
            )

            if database_name is None:
                collection = self.mongo_client.database[
                    collection_name
                ]
            else:
                collection = self.mongo_client.client[
                    database_name
                ][collection_name]

            # Prevent accidental repeated ingestion
            if collection.count_documents({}) > 0:
                raise ValueError(
                    "Collection already contains records. "
                    "Skipping ingestion to prevent duplicates."
                )

            if not records:
                raise ValueError("CSV file contains no records.")

            collection.insert_many(records)

            return len(records)

        except Exception as e:
            raise SensorException(e, sys)

    def export_collection_as_dataframe(
        self,
        collection_name: str,
        database_name: Optional[str] = None
    ) -> pd.DataFrame:

        try:
            if database_name is None:
                collection = self.mongo_client.database[
                    collection_name
                ]
            else:
                collection = self.mongo_client.client[
                    database_name
                ][collection_name]

            # Export records in a consistent order
            records = list(
                collection.find().sort("_id", 1)
            )

            df = pd.DataFrame(records)

            if df.empty:
                raise ValueError(
                    "MongoDB collection contains no records."
                )

            # Remove MongoDB-generated ID
            df = df.drop(
                columns=["_id"],
                errors="ignore"
            )

            # Replace missing sensor readings
            df = df.replace("na", np.nan)

            return df

        except Exception as e:
            raise SensorException(e, sys)
