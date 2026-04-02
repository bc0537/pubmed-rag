# Data Cleaning

import pandas as pd
import tiktoken

fill_values = {
    'PMID': 'No PMID Provided',
    'Title': 'No Title Provided',
    'Abstract': 'No Abstract Provided',
    'Authors': 'Anonymous /Unknown Author',
    'Journal': 'No Journal Provided',
    'URL': 'No URL Provided',
    'Affiliations': "Affiliation data not available." 
}

class DataCleaning():

    def __init__(self, df: pd.DataFrame, columns_to_drop: list[str] = []):
        self.df = df
        self.columns_to_drop = columns_to_drop

    def normalize_author_string(self, author_str: str) -> str:
        if not author_str:
            return "Unknown"
        # Split by comma, clean each name, and join back
        names = [name.strip().title() for name in str(author_str).split(',')]
        # Join back the names
        author_str = ", ".join(names)
        return author_str

    def clean_dataframe(self):

        # Drop columns that are not needed
        self.df = self.df.drop(columns=self.columns_to_drop)
        print(f"Data Cleaning: Columns dropped: {self.columns_to_drop}")

        # Drop duplicate rows in PMID column
        self.df = self.df.drop_duplicates(subset=['PMID'])
        print(f"Data Cleaning: Duplicate rows in PMID column dropped")

        # Drop rows where Abstract length is less than 50 characters
        self.df = self.df[self.df['Abstract'].str.len() >= 50]
        print(f"Data Cleaning: Rows where Abstract length is less than 50 characters dropped to reduce noise")

        # Fill missing values with the fill_values dictionary
        self.df = self.df.fillna(fill_values)
        print(f"Data Cleaning: Successfully filled missing values")

        self.df['Authors'] = self.df['Authors'].apply(self.normalize_author_string)
        # Remove square brackets and strip whitespace
        self.df['Authors'] = self.df['Authors'].str.replace(r'\[.*?\]', '', regex=True).str.strip()
        print(f" Successfully normalized author names ")


        return self.df
        

           
 