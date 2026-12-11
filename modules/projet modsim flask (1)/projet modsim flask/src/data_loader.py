from pathlib import Path
import pandas as pd


def load_dataset(uploaded_file):
    """Charge un fichier CSV, Excel (.xlsx/.xls) ou ARFF dans un DataFrame."""
    filename = uploaded_file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension == ".csv":
        # sep=None permet à pandas de détecter automatiquement , ; ou tabulation.
        try:
            uploaded_file.stream.seek(0)
            return pd.read_csv(uploaded_file, sep=None, engine="python")
        except UnicodeDecodeError:
            uploaded_file.stream.seek(0)
            return pd.read_csv(uploaded_file, sep=None, engine="python", encoding="latin-1")

    if extension in [".xlsx", ".xls"]:
        uploaded_file.stream.seek(0)
        return pd.read_excel(uploaded_file)

    if extension == ".arff":
        from scipy.io import arff
        uploaded_file.stream.seek(0)
        records, metadata = arff.loadarff(uploaded_file)
        df = pd.DataFrame(records)

        # Les valeurs nominales ARFF sont parfois retournées sous forme de bytes.
        for column in df.select_dtypes(include=["object"]).columns:
            df[column] = df[column].map(
                lambda value: value.decode("utf-8") if isinstance(value, bytes) else value
            )
        return df

    raise ValueError("Format non pris en charge. Utilise CSV, XLSX, XLS ou ARFF.")
