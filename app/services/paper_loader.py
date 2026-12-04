"""
paper_loader.py

Service responsible for:
1. Downloading the research paper dataset
2. Converting it to a pandas DataFrame
3. Validating required columns
4. Cleaning missing values
"""

from typing import List
import pandas as pd
from datasets import load_dataset

from app.core.config import DATASET_NAME, DATASET_SPLIT


class PaperLoader:
    """
    Service for loading and preprocessing research papers.
    """

    REQUIRED_COLUMNS: List[str] = [
        "title",
        "abstract",
    ]

    def __init__(
        self,
        dataset_name: str = DATASET_NAME,
        split: str = DATASET_SPLIT,
    ) -> None:

        self.dataset_name = dataset_name
        self.split = split

    def load_data(self) -> pd.DataFrame:
        """
        Load dataset from Hugging Face and return
        a cleaned pandas DataFrame.
        """

        print("Loading dataset...")

        dataset = load_dataset(
            self.dataset_name,
            split=self.split,
        )

        df = pd.DataFrame(dataset)

        self._validate_columns(df)

        df = self._clean_dataframe(df)

        print(f"Dataset loaded successfully ({len(df)} papers).")

        return df

    def _validate_columns(self, df: pd.DataFrame) -> None:
        """
        Ensure required columns exist.
        """

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

    def _clean_dataframe(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Remove missing values and whitespace.
        """

        df = df.dropna(subset=self.REQUIRED_COLUMNS)

        df["title"] = df["title"].astype(str).str.strip()

        df["abstract"] = (
            df["abstract"]
            .astype(str)
            .str.replace("\n", " ", regex=False)
            .str.strip()
        )

        df = df.reset_index(drop=True)

        return df